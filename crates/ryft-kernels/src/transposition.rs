//! Kernels that compute the transpose of a kernel. Refer to
//! [`differentiation`](crate::differentiation#shared-elements) for how they accumulate cotangents.

use std::collections::{BTreeMap, HashMap};

use ryft_core::macros::check_count;
use ryft_core::{
    AddOperation, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType,
    AtomId, Context, ConvertElementTypeOperation, CotangentAccumulator, DataType, DifferentiableType,
    DifferentiationError, Dimension, EagerContext, EffectClass, ElementwiseDerivativeAlignment, Instruction,
    InterpretableOperation, MaybeZero, MemberTransposableOperation, Operation, OperationProvider,
    ParallelReduceOperation, PartialEvaluationOutput, PartialValue, Placeholder, ProgramBuilder, ProgramError,
    ProjectedValue, ReduceOperation, ReductionKind, RegionRef, ResidualInputSource, ShardingDimension, StagingContext,
    Tracer, TracingContext, TransposableOperation, TranspositionContext, TranspositionDriver, Type, Typed,
    TypedProgram, Value, ValueProjection, ZeroOperation,
};

use crate::authoring::KernelCallContext;
use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter};
use crate::contracts::KernelEffects;
use crate::differentiation::{differentiable_positions, unsupported_derivative, validate_selection};
use crate::grids::{Grid, GridExecution};
use crate::initialization::{KernelInitializationError, WindowQualification};
use crate::mappings::{BlockMapping, BoundaryPolicy};
use crate::normalization::{
    NormalizedKernel, PortableProgram, parameter_positions, rewrite_region, without_unused_loads,
};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::transforms::KernelTransformError;
use crate::validation::KernelParameterAccess;

/// Transpose of a kernel, returned by [`VerifiedKernel::transpose`](crate::VerifiedKernel::transpose),
/// [`VerifiedKernel::pullback`](crate::VerifiedKernel::pullback) and
/// [`VerifiedKernel::pullback_with_saved_outputs`](crate::VerifiedKernel::pullback_with_saved_outputs).
/// It maps the inputs that these functions describe to the cotangents of the selected inputs of the original kernel.
///
/// Grid points that read the same element of an input all contribute to its cotangent. The transpose can therefore
/// consist of several [kernels](Self::definitions) and of array operations that combine their outputs. Refer to
/// [`differentiation`](crate::differentiation#shared-elements) for when this happens. [`Self::apply`] performs the
/// whole computation in any [`Context`], and [`Self::interpret`] runs it on host arrays.
#[derive(Clone, Debug)]
pub struct KernelTranspose<Extension: KernelExtension = NoKernelExtension> {
    /// Refer to [`Self::definitions`].
    definitions: Vec<KernelDefinition<Extension>>,

    /// Position of the cotangent that each output of each definition contributes to.
    cotangent_indices: Vec<Vec<usize>>,

    /// Types of the cotangents that the transpose returns.
    cotangent_types: Vec<ArrayType>,
}

impl<Extension: KernelExtension> KernelTranspose<Extension> {
    /// Returns the kernels of this transpose in call order. Each of them was verified with the limit of the
    /// [`VerifiedKernel`](crate::VerifiedKernel) that it comes from.
    ///
    /// Every kernel takes the inputs of the transpose, even those that it does not use. A kernel then takes initial
    /// values for its read-write parameters, which must be zeros. Its outputs are cotangents or parts of them. If the
    /// grid has no points, then the kernels store nothing and [`Self::apply`] returns zeros without calling them.
    #[inline]
    pub fn definitions(&self) -> &[KernelDefinition<Extension>] {
        &self.definitions
    }

    /// Applies this transpose to `inputs` in `context` and returns the cotangents of the selected inputs of the
    /// original kernel. It binds the array operations that combine the outputs of the kernels in `context`. The
    /// cotangents vary over every manual mesh axis that any of the `inputs` varies over. When a loop accumulates a
    /// half-precision cotangent in `F32`, the other blocks and the reductions use `F32` too. Only the final sum is
    /// converted to the cotangent type.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context of `inputs`.
    ///   - `inputs`: Inputs of the transpose.
    ///   - `call`: Function that applies one of the [definitions](Self::definitions) to its inputs in `context`.
    ///     It is called once for each of them, in order, or never if the grid has no points.
    ///
    /// # Errors
    ///
    /// Returns the errors of `call` and of binding an array operation. The kernels check that the `inputs` match the
    /// signature of the transpose. If no selected input has a cotangent, the transpose still runs a kernel for any
    /// runtime checks. If there are neither cotangents nor checks, it ignores the `inputs` and returns an empty vector.
    pub fn apply<C, F>(&self, context: &C, inputs: &[C::Value], call: F) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = ArrayIrType>,
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
        F: FnMut(&KernelDefinition<Extension>, &[C::Value]) -> Result<Vec<C::Value>, ProgramError>,
    {
        self.apply_with(context, inputs, call, false)
    }

    /// Inlines a tile's pullback in another kernel. Each input and output is the value of one complete tile.
    /// The enclosing kernel chooses which tiles to visit and how to accumulate their contributions. For instance,
    /// a forward loop can sum contributions over columns and its pullback can instead sum over rows.
    ///
    /// ```text
    ///     forward, one program per row       pullback, one program per column
    ///     for column in columns              for row in rows
    ///         total += f(row, column)            dr, dc = pullback(row, column, seed)
    ///                                            add_to_tile(row, dr)
    ///                                            total += dc
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::apply`] and of replaying a body in `context`. Inlining requires a kernel
    /// without grid axes, prefetched scalars, read-write parameters, partial windows, runtime checks or
    /// operations specific to a backend.
    pub fn inline<C, E: KernelExtension>(&self, context: &C, inputs: &[C::Value]) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<E>>,
    {
        self.inline_with(context, inputs, false)
    }

    /// Like [`Self::inline`], but returns `BF16` and `F16` cotangents in `F32` for accumulation across tiles.
    /// If a conversion from an `F32` dot product to the cotangent type feeds only the return value, the caller
    /// receives the product before rounding. This can change the sum across tiles. Intermediate conversions,
    /// including rounding a product's seed, still take place.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::inline`].
    pub fn inline_for_accumulation<C, E: KernelExtension>(
        &self,
        context: &C,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<E>>,
    {
        self.inline_with(context, inputs, true)
    }

    /// Applies this transpose to host arrays with [`KernelDefinition::interpret`].
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Inputs of the transpose.
    ///   - `maximum_programs`: Limit for the verification of each kernel call.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::apply`] and [`KernelDefinition::interpret`].
    pub fn interpret(&self, inputs: Vec<Array>, maximum_programs: usize) -> Result<Vec<Array>, ProgramError>
    where
        Extension: InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
        EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Context<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
    {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let into_array = |value| match value {
            ArrayIrValue::Array(array) => array,
            _ => unreachable!("kernel calls take and return only arrays"),
        };
        let inputs = inputs.into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>();
        let outputs = self.apply(&context, &inputs, |definition, inputs| {
            let inputs = inputs.iter().cloned().map(into_array).collect();
            Ok(definition.interpret(inputs, maximum_programs)?.into_iter().map(ArrayIrValue::Array).collect())
        })?;
        Ok(outputs.into_iter().map(into_array).collect())
    }

    /// Defers the final conversion of half-precision cotangents when the caller accumulates more contributions.
    fn apply_with<C, F>(
        &self,
        context: &C,
        inputs: &[C::Value],
        mut call: F,
        accumulate: bool,
    ) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = ArrayIrType>,
        C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
        F: FnMut(&KernelDefinition<Extension>, &[C::Value]) -> Result<Vec<C::Value>, ProgramError>,
    {
        let bind = |operation: ArrayOperation<_>, inputs: &[C::Value]| -> Result<C::Value, ProgramError> {
            let mut outputs = context.bind(operation, vec![], inputs)?;
            check_count!("output", outputs, 1, ProgramError);
            Ok(outputs.remove(0))
        };
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();

        let mut cotangents = vec![None; self.cotangent_types.len()];
        for (definition, positions) in self.definitions.iter().zip(&self.cotangent_indices) {
            let operation = definition.operation();
            let has_points = !operation.grid().axes().iter().any(|axis| *axis.extent() == Dimension::Static(0));
            let needs_zeros =
                |output: &KernelParameter| !has_points || output.access() == KernelParameterAccess::ReadWrite;
            let outputs =
                operation.parameters().iter().filter(|output| output.access() != KernelParameterAccess::ReadOnly);

            let mut zeros = Vec::new();
            if outputs.clone().any(needs_zeros) {
                // Zeros must have the placement that the kernel gives to its other outputs, so infer their types as if
                // all of its outputs were write-only.
                let write_only = operation.parameters().iter().map(|parameter| match parameter.access() {
                    KernelParameterAccess::ReadOnly => parameter.clone(),
                    _ => parameter.clone().with_access(KernelParameterAccess::WriteOnly),
                });
                let write_only = KernelCallOperation::from_parts(
                    operation.grid().clone(),
                    write_only.collect(),
                    operation.coordinate_types().to_vec(),
                    Vec::new(),
                )
                .map_err(ProgramError::custom)?;
                for (r#type, output) in write_only.output_types_for(&input_types)?.into_iter().zip(outputs) {
                    let ArrayIrType::Array(r#type) = r#type else { unreachable!() };
                    if needs_zeros(output) {
                        zeros.push(bind(ArrayOperation::Zero(ZeroOperation::new(r#type)), &[])?);
                    }
                }
            }

            let blocks = if has_points { call(definition, &[inputs, &zeros].concat())? } else { zeros };
            check_count!("output", blocks, positions.len(), ProgramError);

            for ((mut block, output), &position) in
                blocks.into_iter().zip(operation.parameter_output_types()).zip(positions)
            {
                let leading_axis_count = output.rank() - self.cotangent_types[position].rank();
                if leading_axis_count > 0 {
                    let sum = ReduceOperation::new((0..leading_axis_count).collect(), ReductionKind::Sum);
                    block = bind(ArrayOperation::Reduce(sum), &[block])?;
                }
                cotangents[position] = Some(match cotangents[position].take() {
                    None => block,
                    Some(sum) => bind(ArrayOperation::Add(AddOperation::new()), &[sum, block])?,
                });
            }
        }

        // The body of a transpose has a window for every selected input, even for one that it does not read.
        cotangents
            .into_iter()
            .zip(&self.cotangent_types)
            .map(|(cotangent, target)| {
                let cotangent = cotangent.unwrap();
                let target = target.data_type();
                if !matches!(target, DataType::BF16 | DataType::F16) {
                    return Ok(cotangent);
                }

                let actual = <&ArrayType>::try_from(cotangent.r#type().as_ref())?.data_type();
                if (accumulate && actual == target) || (!accumulate && actual == DataType::F32) {
                    let convert =
                        ConvertElementTypeOperation::new(if accumulate { DataType::F32 } else { target }, false);
                    bind(ArrayOperation::ConvertElementType(convert), &[cotangent])
                } else {
                    Ok(cotangent)
                }
            })
            .collect()
    }

    /// Replays the portable part of each definition after discharging its references.
    fn inline_with<C, E: KernelExtension>(
        &self,
        context: &C,
        inputs: &[C::Value],
        accumulate: bool,
    ) -> Result<Vec<C::Value>, ProgramError>
    where
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<E>>,
    {
        for definition in &self.definitions {
            definition.validate_inlining()?;
        }

        self.apply_with(
            context,
            inputs,
            |definition, inputs| {
                // Discharge all the references. No intermediate array crosses a kernel call boundary.
                let kernel = NormalizedKernel::new(definition, &[]).map_err(ProgramError::custom)?;
                let windows = (0..definition.operation().parameter_input_types().count()).collect::<Vec<_>>();
                let values = kernel.value_program(&windows)?;
                let values = if accumulate { product_contributions(values)? } else { values };
                let body = values.map_operations(|operation| Ok(KernelOperation::Portable(operation.clone())))?;
                body.entry_region_ref().interpret_in_context(context, inputs.to_vec())
            },
            accumulate,
        )
    }
}

impl<Extension: KernelExtension> KernelDefinition<Extension> {
    /// Derives this tile's pullback and inlines it in the kernel being traced. The returned cotangents follow
    /// `input_indices` in order. As in [`KernelTranspose::inline_for_accumulation`], half-precision cotangents are
    /// returned in `F32` so the caller can sum contributions from several tiles before rounding.
    ///
    /// # Parameters
    ///
    ///   - `primals`: All input tiles in call order. The first tile supplies the tracing context.
    ///   - `input_indices`: Distinct input positions for which to return cotangents. An integer or Boolean tile
    ///     can be a primal, but has no cotangent to select.
    ///   - `seeds`: Distinct output positions paired with their cotangents. Unselected outputs contribute zero.
    ///   - `saved_outputs`: Distinct output positions paired with values from this same forward evaluation.
    ///     Saving an output avoids recomputing it and is independent of seeding it. An output may appear in both.
    ///
    /// # Errors
    ///
    /// Returns an error for missing primals, mismatched tile types or selections without a cotangent slot.
    /// Propagates errors from [`Self::verify`],
    /// [`VerifiedKernel::pullback_with_saved_outputs`](crate::VerifiedKernel::pullback_with_saved_outputs)
    /// and [`KernelTranspose::inline_for_accumulation`]. Only pure kernels over whole arrays can be inlined.
    pub fn inline_pullback_for_accumulation<C, E: KernelExtension, const N: usize>(
        &self,
        primals: &[&ProjectedValue<ArrayType, Tracer<C>>],
        input_indices: [usize; N],
        seeds: &[(usize, &ProjectedValue<ArrayType, Tracer<C>>)],
        saved_outputs: &[(usize, &ProjectedValue<ArrayType, Tracer<C>>)],
    ) -> Result<[ProjectedValue<ArrayType, Tracer<C>>; N], ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<E>>,
    {
        let first = primals.first().ok_or_else(|| ProgramError::InvalidArgument {
            message: "inlining a pullback requires at least one primal tile".to_owned(),
        })?;
        let verified = self.verify().map_err(ProgramError::custom)?;
        self.validate_inlining()?;
        let call = self.operation();
        let inputs = call.parameter_input_types().collect::<Vec<_>>();
        let outputs = call.parameter_output_types().collect::<Vec<_>>();
        check_count!("input", primals, inputs.len(), ProgramError);
        let output_indices = seeds.iter().map(|&(index, _)| index).collect::<Vec<_>>();
        let saved_indices = saved_outputs.iter().map(|&(index, _)| index).collect::<Vec<_>>();
        let pullback = verified
            .pullback_with_saved_outputs(&input_indices, &output_indices, &saved_indices)
            .map_err(ProgramError::custom)?;

        // The pullback validates the indices but omits zero spaces. Here each selection must have its own slot.
        let cotangent = |role: &str, index: usize, primal: &ArrayType| {
            let cotangent = primal.cotangent().map_err(ProgramError::custom)?;
            if cotangent.is_zero_space() {
                return Err(ProgramError::InvalidArgument {
                    message: format!("kernel {role} {index} has no cotangent"),
                });
            }
            Ok(cotangent)
        };

        for index in input_indices {
            cotangent("input", index, inputs[index])?;
        }

        // Check even unused arguments, including when an empty selection generates no transpose body.
        let mut arguments = Vec::with_capacity(primals.len() + saved_outputs.len() + seeds.len());
        let mut push = |role: &str, index, tile: &ProjectedValue<ArrayType, Tracer<C>>, expected: &ArrayType| {
            if !expected.is_refined_by(&tile.r#type()) {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "expected {} {} to have type `{}`, got `{}`",
                        role,
                        index,
                        expected,
                        tile.r#type()
                    ),
                });
            }
            arguments.push(tile.value().clone());
            Ok(())
        };

        for (index, tile) in primals.iter().enumerate() {
            push("input", index, tile, inputs[index])?;
        }

        for &(index, tile) in saved_outputs {
            push("saved output", index, tile, outputs[index])?;
        }

        for &(index, tile) in seeds {
            let expected = cotangent("output", index, outputs[index])?;
            push("seed for output", index, tile, &expected)?;
        }

        let cotangents = pullback.inline_for_accumulation(first.value().context(), &arguments)?;
        let tiles = cotangents.into_iter().map(ValueProjection::into_projected).collect::<Result<Vec<_>, _>>()?;
        tiles
            .try_into()
            .map_err(|tiles: Vec<_>| ProgramError::InvalidOutputCount { expected: N, actual: tiles.len() })
    }

    /// Checks the original kernel as well as each generated transpose, which may have different windows.
    fn validate_inlining(&self) -> Result<(), ProgramError> {
        let call = self.operation();
        if !call.grid().axes().is_empty()
            || !call.prefetch_types().is_empty()
            || call.parameters().iter().any(|parameter| {
                parameter.access() == KernelParameterAccess::ReadWrite
                    || parameter.mapping().boundary_policy() != BoundaryPolicy::InBounds
                    || parameter.r#type().static_dimensions().as_deref() != Some(parameter.mapping().block_shape())
            })
            || self.body().entry_region_ref().instructions_in_closure().any(|(_, instruction)| {
                !matches!(instruction.operation(), KernelOperation::Portable(_))
                    || instruction.operation().effects().declares(EffectClass::OrderedAssertion)
            })
        {
            return Err(ProgramError::UnsupportedOperation {
                message: "inlining a kernel transpose requires a single pure program over whole arrays".to_owned(),
            });
        }
        Ok(())
    }

    /// Transposes this definition as described in [`VerifiedKernel::transpose`](crate::VerifiedKernel::transpose). The
    /// caller must establish the requirements of [`VerifiedKernel::pushforward`](crate::VerifiedKernel::pushforward) on
    /// the parameters, the effects and the grid.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Positions of the selected inputs.
    ///   - `output_indices`: Positions of the selected outputs.
    ///   - `input_positions`: Position by which errors refer to each selected input.
    ///   - `maximum_programs`: Limit for the verification of each new kernel.
    pub(crate) fn transposed(
        &self,
        input_indices: &[usize],
        output_indices: &[usize],
        input_positions: &[usize],
        maximum_programs: usize,
    ) -> Result<KernelTranspose<Extension>, KernelTransformError> {
        let call = self.operation();
        let (inputs, outputs) = parameter_positions(call);
        validate_selection("input", input_indices, inputs.len())?;
        validate_selection("output", output_indices, outputs.len())?;

        let linear_inputs = differentiable_positions(input_indices.iter().copied(), call, &inputs)?;
        let linear_outputs = differentiable_positions(output_indices.iter().copied(), call, &outputs)?;
        let kernel = NormalizedKernel::new(self, &linear_inputs)?;
        let (windows, output_windows) = parameter_positions(kernel.call());

        // Each window of a selected input has a cotangent block. Collect the positions of these windows among the
        // inputs of the value program and the positions of the cotangents that their blocks contribute to.
        let mut linear_windows = Vec::new();
        let mut cotangent_indices = Vec::new();
        for (cotangent, &input) in linear_inputs.iter().enumerate() {
            for window in kernel.windows(inputs[input]) {
                linear_windows.push(windows.binary_search(&window).unwrap());
                cotangent_indices.push(cotangent);
            }
        }

        let cotangent_types = linear_inputs
            .iter()
            .map(|&input| call.parameters()[inputs[input]].r#type().cotangent())
            .collect::<Result<Vec<_>, _>>()?;
        let mut accumulation_types = cotangent_types.clone();
        let is_atomic = |block: usize| kernel.tile_access(windows[linear_windows[block]]).is_some();

        // Compute the cotangent blocks at one grid point. The value program takes the other read-only windows,
        // the output cotangents, the grid coordinates and the results of the separate loads, in that order.
        let values: PortableProgram = {
            let known_windows =
                (0..windows.len()).filter(|window| !linear_windows.contains(window)).collect::<Vec<_>>();

            // Partial evaluation usually puts loads in the known part of the program. A loop with loads stays whole
            // even if the linear part of its state is unused. A condition also stays whole if there is nothing to
            // split off (e.g., because the only point of a grid axis decides a nested condition). Loads have no
            // transpose, so load any windows that the linear part still reads at the start of the body.
            let mut values_windows = linear_windows.clone();
            let partition = loop {
                let values = kernel
                    .value_program(&values_windows)
                    .and_then(|values| values.with_outputs(&linear_outputs))
                    .and_then(without_unused_loads)
                    .map_err(KernelError::from)?;
                let input_known =
                    (0..values.input_count()).map(|input| !linear_windows.contains(&input)).collect::<Vec<_>>();
                let partition = values.partition(&input_known).map_err(KernelError::from)?;

                // The linear part receives the references that it still reads from the known part.
                let known = partition.known_program();
                let values_count = values_windows.len();
                for ((&window, atom), r#type) in
                    known_windows.iter().zip(known.input_ids()).zip(known.input_types().iter())
                {
                    if r#type.is_reference() && known.output_ids().contains(atom) {
                        values_windows.push(window);
                    }
                }
                if values_windows.len() == values_count {
                    break partition;
                }
            };

            let known = partition.known_program();
            let linear = partition.residual_program();

            let residual_indices = linear_windows
                .iter()
                .map(|&input| {
                    let source = ResidualInputSource::UnknownInput(input);
                    partition.residual_inputs().iter().position(|&candidate| candidate == source).unwrap()
                })
                .collect::<Vec<_>>();

            let transpose = linear.transpose_with_respect_to(&residual_indices, &[])?;

            // Every window of an input contributes to the same cotangent. Include ordinary windows in the wider sum
            // when another window of the input requires atomic additions.
            let mut atomic_inputs = vec![false; linear_inputs.len()];
            for (block, &index) in cotangent_indices.iter().enumerate() {
                atomic_inputs[index] |= is_atomic(block);
            }
            let transpose =
                widen_sums(transpose, |block| atomic_inputs[cotangent_indices[block]]).map_err(KernelError::from)?;

            // The known program returns the outputs independent of the linear inputs first. Their cotangents have
            // no effect. The remaining outputs supply the values that the linear program takes after its linear inputs.
            let mut builder = ProgramBuilder::new();
            let known_types = known.input_types();
            let (window_types, other_types) = known_types.split_at(known_windows.len());
            let mut known_inputs =
                window_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
            let mut transpose_inputs = Vec::with_capacity(transpose.input_count());
            let mut known_output_count = 0;
            for output in partition.outputs() {
                let r#type = match *output {
                    PartialEvaluationOutput::Known(index) => {
                        known_output_count += 1;
                        &known.output_types()[index]
                    }
                    PartialEvaluationOutput::Unknown(index) => &linear.output_types()[index],
                };

                let cotangent = builder.add_input(r#type.cotangent()?);
                if output.is_unknown() {
                    transpose_inputs.push(cotangent);
                }
            }

            known_inputs.extend(other_types.iter().map(|r#type| builder.add_input(r#type.clone())));

            let known_outputs = builder.splice_program(known, &known_inputs).map_err(KernelError::from)?;
            transpose_inputs.extend_from_slice(&known_outputs[known_output_count..]);
            let mut cotangents = builder.splice_program(&transpose, &transpose_inputs).map_err(KernelError::from)?;

            // A single input can supply tiles to a loop and other windows outside it. Widen the other blocks before
            // any carry steps add to them. The kernel recovers atomic updates directly from slices, so it widens each
            // tile there without ever converting a whole array.
            let block_types = transpose.output_types();
            for (block, &index) in cotangent_indices.iter().enumerate() {
                let ArrayIrType::Array(r#type) = &block_types[block] else { unreachable!() };
                if matches!(cotangent_types[index].data_type(), DataType::BF16 | DataType::F16)
                    && (is_atomic(block) || r#type.data_type() == DataType::F32)
                {
                    accumulation_types[index] = cotangent_types[index].clone().with_data_type(DataType::F32);
                }
            }

            for (block, &index) in cotangent_indices.iter().enumerate() {
                let ArrayIrType::Array(r#type) = &block_types[block] else { unreachable!() };
                if !is_atomic(block) && r#type.data_type() != accumulation_types[index].data_type() {
                    let convert =
                        ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false));
                    cotangents[block] = builder
                        .add_instruction(convert, vec![], vec![cotangents[block]], None)
                        .map_err(KernelError::from)?[0];
                }
            }

            let (input_count, output_count) = (builder.input_ids().len(), cotangents.len());
            builder
                .build(cotangents, vec![Placeholder; input_count], vec![Placeholder; output_count])
                .map_err(KernelError::from)?
        };

        // All kernels of the transpose take the other inputs and the cotangents of the outputs.
        let parameters = kernel.call().parameters();
        let known_inputs = (0..inputs.len()).filter(|input| !linear_inputs.contains(input));
        let mut derived_inputs = known_inputs
            .map(|input| kernel.input(inputs[input], call.parameters()[inputs[input]].r#type().into_owned()))
            .collect::<Result<Vec<_>, _>>()?;
        for &output in &linear_outputs {
            let r#type = parameters[output_windows[output]].r#type().cotangent()?;
            derived_inputs.push(kernel.input(outputs[output], r#type)?);
        }

        // The memory for partial cotangents is limited by the size of all arrays that the transpose takes and returns.
        let input_types = derived_inputs.iter().map(|input| input.r#type().into_owned());
        let mut maximum_size = 0usize;
        for r#type in input_types.chain(cotangent_types.iter().cloned()) {
            let addressing = ArrayAddressing::new(r#type).map_err(KernelError::from)?;
            maximum_size = maximum_size.saturating_add(addressing.storage_byte_len());
        }

        // A pullback transposes a kernel that its caller never sees, so errors describe the input by its type too.
        let unsupported = |block: usize, reason: String| {
            let input = linear_inputs[cotangent_indices[block]];
            let position = input_positions[input_indices.iter().position(|&index| index == input).unwrap()];
            let r#type = call.parameters()[inputs[input]].r#type();
            KernelTransformError::Unsupported {
                message: format!(
                    "a kernel cannot be transposed with respect to input {position} of type `{type}` because {reason}",
                ),
            }
        };

        // Verification of the original kernel requires a static grid.
        let extents = call.grid().static_extents().unwrap();
        let varying_axes = (0..extents.len()).filter(|&axis| extents[axis] > 1).collect::<Vec<_>>();
        let accumulation = |block: usize, shared_axes: &[usize], can_carry: bool| {
            let r#type = accumulation_types[cotangent_indices[block]].clone();
            let addressing = ArrayAddressing::new(r#type).map_err(KernelError::from)?;

            // Allow one widened sum even if it exceeds the budget for extra copies. Keep the budget of every other
            // input unchanged so its reduction order stays the same.
            let size = addressing.storage_byte_len();
            Accumulation::new(shared_axes, can_carry, &extents, size, maximum_size.max(size))
                .map_err(|reason| unsupported(block, reason))
        };

        // Grid points that differ only along axes which a mapping does not use have the same window. Assume that all
        // other windows are disjoint and let verification decide.
        let mut accumulations = Vec::with_capacity(linear_windows.len());
        for (block, &window) in linear_windows.iter().enumerate() {
            if is_atomic(block) {
                // A disconnected input leaves its initial zeros untouched and needs no atomic instruction.
                let output = values.output_ids()[block];
                if accumulation_types[cotangent_indices[block]].data_type() != DataType::F32
                    && !values
                        .instructions()
                        .iter()
                        .any(|step| step.outputs() == [output] && step.operation().is_zero(0))
                {
                    return Err(unsupported(block, "atomic tile additions require an `F32` accumulator".to_owned()));
                }
                accumulations.push(Accumulation { leading_axes: Vec::new(), carry_axis: None });
                continue;
            }

            let mapping = parameters[windows[window]].mapping().program();
            let mapping = mapping.clone().into_simplified().map_err(KernelError::from)?;
            let instruction_inputs = mapping.instructions().iter().flat_map(|instruction| instruction.inputs());
            let used = instruction_inputs.chain(mapping.output_ids()).collect::<Vec<_>>();
            let shared_axes = varying_axes.iter().copied().filter(|&axis| !used.contains(&&mapping.input_ids()[axis]));
            accumulations.push(accumulation(block, &shared_axes.collect::<Vec<_>>(), true)?);
        }

        // Atomic updates work with any grid order. Let them share an existing kernel even if every other output needs
        // a carry axis.
        let atomic_axis = accumulations
            .iter()
            .enumerate()
            .filter(|&(block, _)| !is_atomic(block))
            .map(|(_, accumulation)| accumulation.carry_axis)
            .min()
            .flatten();
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for (block, accumulation) in accumulations.iter().enumerate() {
            let axis = if is_atomic(block) { atomic_axis } else { accumulation.carry_axis };
            groups.entry(axis).or_default().push(block);
        }

        // Without input cotangents, the windows come from the verified kernel. Only checks that survive verification
        // require a launch.
        if groups.is_empty() {
            let effects = call.effect_classes(true).union(self.body().effects().classes());
            if effects.contains(EffectClass::OrderedAssertion) {
                groups.insert(None, Vec::new());
            }
        }

        let split_tiles = groups.len() > 1 && (0..linear_windows.len()).any(is_atomic);
        let mut definitions = Vec::with_capacity(groups.len());
        let mut positions = Vec::with_capacity(groups.len());
        for (carry_axis, blocks) in groups {
            // The derived grid points are independent of each other, except for the steps of the new carry axis.
            let axes = call.grid().axes().iter().enumerate().map(|(axis, grid_axis)| {
                let is_sequential = Some(axis) == carry_axis;
                let execution = if is_sequential { GridExecution::Sequential } else { GridExecution::Parallel };
                grid_axis.clone().with_execution(execution)
            });
            let grid = Grid::new(axes.collect()).map_err(KernelError::from)?;
            let mut values = values.clone().with_outputs(&blocks).map_err(KernelError::from)?;
            if split_tiles && carry_axis != atomic_axis {
                values = without_tile_sums(&values).map_err(KernelError::from)?;
            }

            let parameter = |block: usize, accumulation: &Accumulation| {
                let mapping = parameters[windows[linear_windows[block]]].mapping();
                accumulation.parameter(accumulation_types[cotangent_indices[block]].clone(), mapping, &extents)
            };

            let mut outputs = Vec::with_capacity(blocks.len());
            for &block in &blocks {
                // The first step of a carry axis can initialize a window only if verification recognizes the axis.
                // Otherwise, the caller supplies the zeros that the steps add to.
                let mut output = parameter(block, &accumulations[block])?;
                if is_atomic(block)
                    || WindowQualification::new(&grid, &output, true).carry_axis(output.access()) != carry_axis
                {
                    output = output.with_access(KernelParameterAccess::ReadWrite);
                }
                outputs.push((windows[linear_windows[block]], output));
            }

            // Verification can find that two grid points share elements or that no grid point stores some of them.
            // Every repetition changes an output for good, so this terminates.
            let definition = loop {
                let definition = kernel.with_value_program(grid.clone(), &derived_inputs, &outputs, &values)?;
                let Err(error) = definition.verify_with_limit(maximum_programs).map(drop) else { break definition };

                match error {
                    KernelInitializationError::OverlappingWindows { parameter: index }
                        if let Some(position) = index.checked_sub(derived_inputs.len())
                            && !is_atomic(blocks[position])
                            && accumulations[blocks[position]].leading_axes != varying_axes =>
                    {
                        let (block, access) = (blocks[position], outputs[position].1.access());
                        accumulations[block] = accumulation(block, &varying_axes, false)?;
                        outputs[position].1 = parameter(block, &accumulations[block])?.with_access(access);
                    }
                    // A kernel with one read-write parameter has no further derivatives. Change all outputs whose
                    // coverage only an enumeration of the grid can prove, which avoids an enumeration for each of them.
                    KernelInitializationError::IncompleteOutput { parameter: index }
                        if let Some(position) = index.checked_sub(derived_inputs.len()) =>
                    {
                        for (index, (_, output)) in outputs.iter_mut().enumerate() {
                            if index == position
                                || !matches!(
                                    WindowQualification::new(&grid, output, true),
                                    WindowQualification::Tiled(_)
                                )
                            {
                                *output = output.clone().with_access(KernelParameterAccess::ReadWrite);
                            }
                        }
                    }
                    // A read-write parameter needs no proof that the grid covers it.
                    KernelInitializationError::QualificationLimit { .. }
                        if outputs.iter().any(|(_, output)| output.access() == KernelParameterAccess::WriteOnly) =>
                    {
                        for (_, output) in &mut outputs {
                            *output = output.clone().with_access(KernelParameterAccess::ReadWrite);
                        }
                    }
                    KernelInitializationError::QualificationLimit { programs, maximum }
                        if let Some(position) = outputs.iter().position(|(_, output)| {
                            matches!(WindowQualification::new(&grid, output, true), WindowQualification::Enumerate)
                        }) =>
                    {
                        let reason = format!(
                            "verification must compare the windows of its cotangent at all {programs} grid points, \
                             which exceeds the limit of {maximum} that `KernelDefinition::verify_with_limit` can raise",
                        );
                        return Err(unsupported(blocks[position], reason));
                    }
                    error => return Err(error.into()),
                }
            };

            definitions.push(definition);
            positions.push(blocks.iter().map(|&block| cotangent_indices[block]).collect());
        }

        Ok(KernelTranspose { definitions, cotangent_indices: positions, cotangent_types })
    }
}

impl TransposableOperation<ArrayIrValue<Array>, Self> for KernelOperation {
    fn transpose<D: TranspositionDriver<ArrayIrValue<Array>, Self>>(
        &self,
        context: &mut TranspositionContext<ArrayIrValue<Array>, Self>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<ArrayIrValue<Array>, Self>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<ArrayIrValue<Array>, Self>>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        match self {
            Self::Portable(operation) => operation.transpose_in_parent(context, driver, inputs, outputs, accumulators),
            Self::Call(call) => {
                call.transpose_in_family(context, driver, inputs, outputs, accumulators, |call, body| {
                    KernelDefinition::new(call.clone(), body.to_program())
                })
            }
            Self::Composite(operation) => operation.transpose(context, driver, inputs, outputs, accumulators),
            Self::CompositeTranspose(operation) => operation.transpose(context, driver, inputs, outputs, accumulators),
            Self::Scratch(_)
            | Self::TileLoad(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedLoad(_)
            | Self::MaskedStore(_)
            | Self::MaskedSwap(_)
            | Self::MaskedAtomicAddUpdate(_)
            | Self::WindowMask(_)
            | Self::Extension(_) => Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel operation `{}` must be transposed through its complete kernel call",
                    self.name(),
                ),
            }
            .into()),
        }
    }
}

impl KernelCallOperation {
    /// Transposes a call to this kernel that belongs to a program of another operation family. An operation family that
    /// can hold kernel calls uses this function in its [`TransposableOperation::transpose`] implementation.
    ///
    /// The rule replaces the call with the calls and array operations of the [`KernelTranspose`] that
    /// [`VerifiedKernel::transpose`](crate::VerifiedKernel::transpose) derives from its body. The kernel must be linear
    /// in all unknown inputs together. If no output has a cotangent or no input needs one, then the rule only keeps the
    /// runtime checks of the kernel.
    ///
    /// # Parameters
    ///
    ///   - `context`: Transposition context of the instruction.
    ///   - `driver`: Transposition driver that provides the kernel body as its only region.
    ///   - `inputs`: Known values of the inputs, or the types of the inputs with respect to which to transpose.
    ///   - `outputs`: Cotangents of the outputs.
    ///   - `accumulators`: Destinations of the input cotangents.
    ///   - `definition`: Function that recovers the [`KernelDefinition`] of a call from its body in the enclosing
    ///     family. The rule only calls it if it needs the transpose.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] if the kernel has no automatic transpose or if an unknown input
    /// has no cotangent. It also returns the errors of `definition` and of staging the new operations.
    pub fn transpose_in_family<V, O, D, Extension, F>(
        &self,
        context: &mut TranspositionContext<V, O>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<V, O>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<V, O>>>],
        accumulators: &[CotangentAccumulator],
        definition: F,
    ) -> Result<(), DifferentiationError>
    where
        V: Value<Type = ArrayIrType> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        O: Operation<Type = ArrayIrType>
            + From<ArrayOperation<<V as ValueProjection<ArrayType>>::Projected>>
            + OperationProvider<ArrayIrType, AddOperation<ArrayIrType>, Operation = O>,
        TracingContext<V, O>:
            KernelCallContext<Extension, Value = Tracer<TracingContext<V, O>>, Constant = V, Operation = O>,
        Tracer<TracingContext<V, O>>: Value<Type = ArrayIrType>
            + ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
        D: TranspositionDriver<V, O>,
        Extension: KernelExtension,
        F: FnOnce(&Self, RegionRef<'_, V, O>) -> Result<KernelDefinition<Extension>, KernelError>,
    {
        self.validate_region_count(driver.region_count())?;
        check_count!("input", inputs, self.input_types().len(), ProgramError);
        check_count!("output", outputs, self.parameter_output_types().count(), ProgramError);
        check_count!("accumulator", accumulators, inputs.len(), DifferentiationError);

        // With no destination, only the checks of the call and its body matter. They need no output cotangents.
        let body = driver.region(0)?;
        let outputs = if accumulators.iter().any(CotangentAccumulator::is_needed) { outputs } else { &[] };
        let (output_indices, seeds): (Vec<_>, Vec<_>) = outputs
            .iter()
            .enumerate()
            .filter_map(|(index, output)| Some((index, output.as_value()?.clone())))
            .unzip();
        if seeds.is_empty()
            && KernelEffects::from(self.effects().summary().union(body.effects())) == KernelEffects::Local
        {
            return Ok(());
        }

        // Select every unknown input, even one whose cotangent is ignored. The call only has to be linear in all of
        // them together, and an unknown input has no value that the transposed call could take in its place.
        let mut input_indices = Vec::new();
        let mut arguments = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            match input {
                PartialValue::Known(value) => arguments.push(value.clone()),
                PartialValue::Unknown(r#type) if r#type.cotangent()?.is_zero_space() => {
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "kernel call cannot be transposed because input {index} of type `{type}` is unknown and \
                             has no cotangent, so transpose the program only with respect to inputs that this value \
                             does not depend on",
                        ),
                    }
                    .into());
                }
                PartialValue::Unknown(_) => input_indices.push(index),
            }
        }
        arguments.extend(seeds);

        let definition = definition(self, body).map_err(ProgramError::custom)?;
        let verified = definition.verify().map_err(unsupported_derivative)?;
        let transposed = verified.transpose(&input_indices, &output_indices).map_err(unsupported_derivative)?;
        let cotangents =
            transposed.apply(&**context, &arguments, |definition, inputs| context.call_kernel(definition, inputs))?;
        check_count!("output", cotangents, input_indices.len(), ProgramError);

        // The checks have been staged. Keep the input cotangents structural zeros so earlier rules can skip them.
        if output_indices.is_empty() {
            return Ok(());
        }

        for (index, cotangent) in input_indices.into_iter().zip(cotangents) {
            if accumulators[index].is_needed() {
                let target = inputs[index].r#type().cotangent()?;
                let cotangent = place_cotangent(&**context, cotangent, &target)?;
                accumulators[index].accumulate(context, MaybeZero::Value(cotangent))?;
            }
        }

        Ok(())
    }
}

/// Converts a `cotangent` that a transposed kernel call returned to `target`, which is the cotangent type of the input
/// that it belongs to. All outputs of a kernel call vary over every manual axis that any of its inputs varies over, and
/// they carry no other placement.
fn place_cotangent<C: Context<Type = ArrayIrType>>(
    context: &C,
    mut cotangent: C::Value,
    target: &ArrayIrType,
) -> Result<C::Value, DifferentiationError>
where
    C::Constant: ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
    C::Value: ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
    ArrayOperation<<C::Constant as ValueProjection<ArrayType>>::Projected>: Into<C::Operation>,
{
    let target = <&ArrayType>::try_from(target)?;

    // Each shard along an axis over which the input does not vary holds one contribution to its cotangent. The
    // transposition rule of `CallOperation` sums the cotangents of its inputs in the same way.
    let sharding = <&ArrayType>::try_from(cotangent.r#type().as_ref())?.sharding().cloned();
    if let Some(sharding) = sharding {
        for axis in sharding.varying_manual_axes() {
            if !target.sharding().is_some_and(|target| target.varying_manual_axes().contains(axis)) {
                let sum =
                    ParallelReduceOperation::new(ReductionKind::Sum, axis.clone()).with_mesh(sharding.mesh().clone());
                cotangent = context
                    .bind(
                        ArrayOperation::<<C::Constant as ValueProjection<ArrayType>>::Projected>::from(sum),
                        vec![],
                        &[cotangent],
                    )?
                    .remove(0);
            }
        }
    }

    let cotangent = ValueProjection::<ArrayType>::into_projected(cotangent)?;
    Ok(C::Value::from_projected(cotangent.unalign_cotangent(target)?))
}

/// A product often feeds both an update and a reduction. Share its rounded seed, and keep its result wide
/// when the only use of the conversion is to return a cotangent to the caller.
fn product_contributions(program: PortableProgram) -> Result<PortableProgram, ProgramError> {
    let entry = program.entry_region_ref();
    let producers = entry.region().instruction_by_output();
    let mut used = vec![false; entry.atoms().len()];
    for input in entry.instructions().iter().flat_map(|step| step.inputs()) {
        used[input.index()] = true;
    }

    let mut rounded = HashMap::new();
    rewrite_region(entry, entry.input_types(), &mut |builder, id, step, inputs| {
        let ArrayIrOperation::Array(ArrayOperation::ConvertElementType(convert)) = step.operation() else {
            return Ok(None);
        };
        if id != entry.id() || convert.bitcast() {
            return Ok(None);
        }

        let input = step.inputs()[0];
        let output = step.outputs()[0];
        let source = <&ArrayType>::try_from(entry.atoms()[input.index()].r#type().as_ref())?.data_type();
        let target = convert.data_type();
        if target == DataType::F32 && matches!(source, DataType::BF16 | DataType::F16) {
            rounded.insert((output, source), inputs[0]);
        }
        if source != DataType::F32 || !matches!(target, DataType::BF16 | DataType::F16) {
            return Ok(None);
        }

        if !used[output.index()]
            && entry.output_ids().contains(&output)
            && let Some(index) = producers[input.index()]
            && matches!(entry.instructions()[index].operation(), ArrayIrOperation::Array(ArrayOperation::Dot(_)))
        {
            return Ok(Some(inputs.to_vec()));
        }

        if let Some(&value) = rounded.get(&(input, target)) {
            return Ok(Some(vec![value]));
        }

        let provenance = Some(step.provenance().clone());
        let value = builder.add_instruction(step.operation().clone(), vec![], inputs.to_vec(), provenance)?[0];
        rounded.insert((input, target), value);
        Ok(Some(vec![value]))
    })?
    .into_simplified()
}

/// Marks sums of tile updates in a transposed loop body.
fn tile_sums(body: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>) -> Vec<bool> {
    let mut scatter = vec![false; body.atoms().len()];
    for update in body.instructions() {
        let is_sum = match update.operation() {
            ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)) => true,
            ArrayIrOperation::Array(
                ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::Neg(_)
                | ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Reverse(_)
                | ArrayOperation::Slice(_)
                | ArrayOperation::Pad(_)
                | ArrayOperation::Select(_),
            ) => update.inputs().iter().any(|input| scatter[input.index()]),
            _ => false,
        };

        if is_sum {
            scatter[update.outputs()[0].index()] = true;
        }
    }
    scatter
}

/// Selecting the outputs of a kernel keeps every carry of a live loop. Remove the whole-array cotangents that another
/// kernel writes with atomic additions. Each such carry is used only by its own addition.
fn without_tile_sums(program: &PortableProgram) -> Result<PortableProgram, ProgramError> {
    let entry = program.entry_region_ref();
    let mut used = vec![false; entry.atoms().len()];
    for input in entry.instructions().iter().flat_map(|step| step.inputs()).chain(entry.output_ids()) {
        used[input.index()] = true;
    }

    rewrite_region(entry, entry.input_types(), &mut |builder, id, step, inputs| {
        if id != entry.id() || !matches!(step.operation(), ArrayIrOperation::While(_)) {
            return Ok(None);
        }

        let body = entry.with_id(step.regions()[1])?;
        let scatter = tile_sums(body);
        if !scatter.contains(&true) {
            return Ok(None);
        }

        let conflict = || ProgramError::UnsupportedOperation {
            message: "a kernel with different carry axes cannot separate a tile update from the other loop state"
                .to_owned(),
        };

        let producers = body.region().instruction_by_output();
        let mut keep = Vec::new();
        for (slot, &next) in body.output_ids().iter().enumerate() {
            if !scatter[next.index()] {
                keep.push(slot);
                continue;
            }

            let update = &body.instructions()[producers[next.index()].unwrap()];
            if used[step.outputs()[slot].index()]
                || !matches!(update.operation(), ArrayIrOperation::Array(ArrayOperation::Add(_)))
                || update.inputs()[0] != body.input_ids()[slot]
            {
                return Err(conflict());
            }
        }

        // Both projections reject any remaining use of a dropped input, including by the predicate.
        let condition =
            entry.with_id(step.regions()[0])?.to_program().with_boundary(&keep, &[0]).map_err(|_| conflict())?;
        let body = body.to_program().with_boundary(&keep, &keep).map_err(|_| conflict())?;
        if tile_sums(body.entry_region_ref()).contains(&true) {
            return Err(conflict());
        }

        let regions = vec![builder.import_program(condition), builder.import_program(body)];
        let state = keep.iter().map(|&slot| inputs[slot]).collect();
        let results =
            builder.add_instruction(step.operation().clone(), regions, state, Some(step.provenance().clone()))?;

        // Replay expects all original outputs, including those with no users.
        let mut outputs = inputs.to_vec();
        for (&slot, &result) in keep.iter().zip(results) {
            outputs[slot] = result;
        }

        Ok(Some(outputs))
    })?
    .into_simplified()
}

/// The transpose of a loop initializes each cotangent of an invariant to zero and adds the contribution of each
/// iteration to it. Accumulate half-precision contributions in `F32`, including any terms added outside the loop.
/// Also accumulate the contributions of repeated uses of a loaded tile in the precision of the atomic addition.
fn widen_sums(
    program: PortableProgram,
    accumulates_tiles: impl Fn(usize) -> bool,
) -> Result<PortableProgram, ProgramError> {
    let entry = program.entry_region_ref();
    let producers = program.instruction_by_output();
    let mut wide = vec![false; entry.atoms().len()];
    for (block, &output) in entry.output_ids().iter().enumerate() {
        if accumulates_tiles(block)
            && producers[output.index()]
                .is_some_and(|index| !matches!(entry.instructions()[index].operation(), ArrayIrOperation::While(_)))
            && let ArrayIrType::Array(array) = entry.atoms()[output.index()].r#type().as_ref()
            && matches!(array.data_type(), DataType::BF16 | DataType::F16)
        {
            wide[output.index()] = true;
        }
    }

    for step in entry.instructions() {
        if !matches!(step.operation(), ArrayIrOperation::While(_)) {
            continue;
        }

        // A replayed primal state can also start at zero and add a term on every iteration. Only a cotangent is read
        // solely by its own addition, never by the predicate or to compute another state.
        let condition = entry.with_id(step.regions()[0])?;
        let mut tested = vec![false; condition.atoms().len()];
        for input in condition.instructions().iter().flat_map(|step| step.inputs()).chain(condition.output_ids()) {
            tested[input.index()] = true;
        }

        let body = entry.with_id(step.regions()[1])?;
        let updates = body.region().instruction_by_output();
        let mut uses = vec![0; body.atoms().len()];
        for input in body.instructions().iter().flat_map(|step| step.inputs()).chain(body.output_ids()) {
            uses[input.index()] += 1;
        }

        for (slot, &input) in step.inputs().iter().enumerate() {
            let Some(initial) = producers[input.index()] else { continue };
            let initial_type = entry.atoms()[input.index()].r#type();
            let ArrayIrType::Array(array) = initial_type.as_ref() else { continue };
            let next = body.output_ids()[slot];
            let Some(index) = updates[next.index()] else { continue };
            let update = &body.instructions()[index];
            if matches!(array.data_type(), DataType::BF16 | DataType::F16)
                && entry.instructions()[initial].operation().is_zero(0)
                && !tested[condition.input_ids()[slot].index()]
                && uses[body.input_ids()[slot].index()] == 1
                && uses[next.index()] == 1
                && matches!(update.operation(), ArrayIrOperation::Array(ArrayOperation::Add(_)))
                && update.inputs()[0] == body.input_ids()[slot]
            {
                wide[step.outputs()[slot].index()] = true;
            }
        }
    }

    if !wide.contains(&true) {
        return Ok(program);
    }

    widen_additions(entry, entry.input_types(), wide)?.into_simplified()
}

/// Keep the original precision of products and other consumers of a sum. In particular, leave conversions in the
/// derivative of a dot product in place and convert its result only where it enters the sum.
fn widen_additions(
    region: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>,
    input_types: Vec<ArrayIrType>,
    mut wide: Vec<bool>,
) -> Result<PortableProgram, ProgramError> {
    // A tile loaded before a loop can receive a sum from that loop. Preserve its precision all the way to
    // the store, including through the update of zeros that represents the store in the program over values.
    let producers = region.region().instruction_by_output();
    let is_zero =
        |atom: AtomId| producers[atom.index()].is_some_and(|index| region.instructions()[index].operation().is_zero(0));

    // Widen operations that combine contributions or only change their signs or positions.
    let propagates = |step: &Instruction<_>| match step.operation() {
        ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)) => is_zero(step.inputs()[0]),
        ArrayIrOperation::Array(
            ArrayOperation::Add(_)
            | ArrayOperation::Sub(_)
            | ArrayOperation::Neg(_)
            | ArrayOperation::Reshape(_)
            | ArrayOperation::Transpose(_)
            | ArrayOperation::Reverse(_)
            | ArrayOperation::Slice(_)
            | ArrayOperation::Pad(_)
            | ArrayOperation::Select(_),
        ) => true,
        _ => false,
    };

    for step in region.instructions() {
        if propagates(step) && step.inputs().iter().any(|input| wide[input.index()]) {
            wide[step.outputs()[0].index()] = true;
        }
    }

    // Include sums computed before the first contribution from the loop, keeping the original precision on
    // paths that also contribute to a replayed primal state.
    let mut preserve = vec![false; region.atoms().len()];
    let mut terms = vec![false; region.atoms().len()];
    for output in region.output_ids() {
        preserve[output.index()] = !wide[output.index()];
    }

    for step in region.instructions().iter().rev() {
        if step.outputs().iter().any(|output| preserve[output.index()]) {
            for input in step.inputs() {
                preserve[input.index()] = true;
            }
        }

        if propagates(step) {
            let index = step.outputs()[0].index();
            wide[index] |= terms[index] && !preserve[index];
            if wide[index] {
                for input in step.inputs() {
                    terms[input.index()] = true;
                }
            }
        }
    }

    rewrite_region(region, input_types, &mut |builder, id, step, inputs| {
        if id != region.id() {
            return Ok(None);
        }

        let sum = propagates(step) && wide[step.outputs()[0].index()];
        let provenance = || Some(step.provenance().clone());
        let mut arguments = inputs.to_vec();
        for (&original, argument) in step.inputs().iter().zip(&mut arguments) {
            let original_type = region.atoms()[original.index()].r#type();
            let ArrayIrType::Array(array) = original_type.as_ref() else { continue };
            let target = match array.data_type() {
                DataType::F16 | DataType::BF16 if sum => DataType::F32,
                data_type => data_type,
            };

            let actual = builder.atoms()[argument.index()].r#type();
            if matches!(actual.as_ref(), ArrayIrType::Array(array) if array.data_type() != target) {
                *argument = if is_zero(original) {
                    let zero = ArrayOperation::Zero(ZeroOperation::new(array.clone().with_data_type(target)));
                    builder.add_instruction(zero, vec![], vec![], provenance())?[0]
                } else {
                    let convert = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
                    builder.add_instruction(convert, vec![], vec![*argument], provenance())?[0]
                };
            }
        }

        let attached = if matches!(step.operation(), ArrayIrOperation::While(_))
            && step.outputs().iter().any(|output| wide[output.index()])
        {
            let condition = region.with_id(step.regions()[0])?;
            let body = region.with_id(step.regions()[1])?;
            let mut types = body.input_types();
            let mut sums = vec![false; body.atoms().len()];
            for (slot, output) in step.outputs().iter().enumerate() {
                if wide[output.index()] {
                    let ArrayIrType::Array(array) = &types[slot] else { unreachable!() };
                    let array = array.clone().with_data_type(DataType::F32);
                    let zero = ArrayOperation::Zero(ZeroOperation::new(array.clone()));
                    arguments[slot] = builder.add_instruction(zero, vec![], vec![], provenance())?[0];
                    types[slot] = ArrayIrType::Array(array);
                    sums[body.output_ids()[slot].index()] = true;
                }
            }

            let condition = rewrite_region(condition, types.clone(), &mut |_, _, _, _| Ok(None))?;
            let body = widen_additions(body, types, sums)?;
            vec![builder.import_program(condition), builder.import_program(body)]
        } else if arguments != inputs {
            let regions = step.regions().iter().map(|&id| region.with_id(id)).collect::<Result<Vec<_>, _>>()?;
            builder.import_regions(&regions)?
        } else {
            return Ok(None);
        };

        Ok(Some(builder.add_instruction(step.operation().clone(), attached, arguments, provenance())?.to_vec()))
    })
}

/// How the grid points that share a window of an input add up the cotangent blocks that they compute for it. Each grid
/// point stores its block if there are neither leading axes nor a carry axis.
struct Accumulation {
    /// Grid axes for which the output has a leading axis. Every grid point along them stores its block separately, and
    /// the sum over these axes after the call is the cotangent.
    leading_axes: Vec<usize>,

    /// Sequential grid axis whose steps add their blocks to a single window.
    carry_axis: Option<usize>,
}

impl Accumulation {
    /// Chooses how to accumulate over `shared_axes`. Leading axes keep all grid points parallel, so they take
    /// precedence as long as the output is not larger than `maximum_size`. If it would be larger even with a carry axis
    /// in place of the largest leading axis, then the error is the reason why the kernel has no transpose.
    ///
    /// # Parameters
    ///
    ///   - `shared_axes`: Grid axes along which different points may share elements.
    ///   - `can_carry`: Whether all grid points along `shared_axes` have the same window.
    ///   - `extents`: Extents of the grid.
    ///   - `size`: Size of the cotangent in bytes.
    ///   - `maximum_size`: Limit for the size of the output in bytes.
    fn new(
        shared_axes: &[usize],
        can_carry: bool,
        extents: &[usize],
        size: usize,
        maximum_size: usize,
    ) -> Result<Self, String> {
        let fits = |axes: &[usize]| {
            let size = axes.iter().try_fold(size, |size, &axis| size.checked_mul(extents[axis]));
            size.is_some_and(|size| size <= maximum_size)
        };

        let mut leading_axes = shared_axes.to_vec();
        let mut carry_axis = None;
        if can_carry && !fits(&leading_axes) {
            let largest_axis = (0..leading_axes.len()).rev().max_by_key(|&position| extents[leading_axes[position]]);
            carry_axis = largest_axis.map(|position| leading_axes.remove(position));
        }
        if fits(&leading_axes) {
            return Ok(Self { leading_axes, carry_axis });
        }

        let points = shared_axes.iter().map(|&axis| extents[axis]).collect::<Vec<_>>();
        Err(format!(
            "the grid points along the axes {shared_axes:?} with extents {points:?} may share elements of it, and a \
             separate cotangent of {size} bytes for each of them would exceed the {maximum_size} bytes of all arrays \
             of the transpose, so load the parts of an overlapping window as separate tiles to avoid this",
        ))
    }

    /// Returns the write-only parameter that receives the blocks of a cotangent with type `r#type` and the windows of
    /// `mapping`. A grid point has a window of extent 1 at its coordinate along each leading axis.
    fn parameter(
        &self,
        mut r#type: ArrayType,
        mapping: &BlockMapping,
        extents: &[usize],
    ) -> Result<KernelParameter, KernelError> {
        if self.leading_axes.is_empty() {
            return KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping.clone());
        }

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input_types = mapping.program().input_types();
        let coordinates = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        let mut starts = self.leading_axes.iter().map(|&axis| coordinates[axis]).collect::<Vec<_>>();
        starts.extend(builder.splice_program(mapping.program(), &coordinates)?);
        let block_shape = [&vec![1; self.leading_axes.len()], mapping.block_shape()].concat();
        for &axis in self.leading_axes.iter().rev() {
            r#type = r#type
                .batched(0, Dimension::Static(extents[axis]), ShardingDimension::Replicated)
                .map_err(ProgramError::from)?;
        }

        let (input_count, rank) = (coordinates.len(), starts.len());
        let program = builder.build(starts, vec![Placeholder; input_count], vec![Placeholder; rank])?;
        let mapping = BlockMapping::new(program, block_shape, mapping.boundary_policy())?;

        KernelParameter::new(r#type, KernelParameterAccess::WriteOnly, mapping)
    }
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{EmptyRegionDriver, Reshape, Tracer, TracingContext};
    use ryft_macros::kernel;

    use crate::authoring::KernelCallContext;
    use crate::differentiation::tests::integer_matrix;
    use crate::grids::GridExecution::{Parallel, Sequential};
    use crate::initialization::DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
    use crate::memory::ScratchOperation;
    use crate::transforms::tests::scalar_copy_definition;

    use super::*;

    /// Returns a one-element matrix product with half-precision operands and a single-precision result.
    fn half_product_definition() -> KernelDefinition {
        #[kernel(crate = "crate")]
        fn product(
            #[input(data_type = BF16, rank = 2)] x: &Array,
            #[input(data_type = BF16, rank = 2)] y: &Array,
            #[output(data_type = F32, shape = [1, 1])] z: &mut Array,
        ) {
            z.store(x.load().dot::<f32>(y.load(), cotangent = bf16));
        }

        let tile = ArrayType::new_static(DataType::BF16, [1, 1]);
        product::definition(&tile, &tile).unwrap()
    }

    /// Returns a kernel that multiplies the elements of `x` with a weight.
    fn weighted_definition(count: usize) -> KernelDefinition {
        #[kernel(crate = "crate", grid(i = x.shape()[0]))]
        fn weighted(
            #[input(data_type = F32, rank = 0)] weight: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.load() * weight.load().broadcast([1], []));
        }

        weighted::definition(&ArrayType::scalar(DataType::F32), &ArrayType::new_static(DataType::F32, [count])).unwrap()
    }

    /// Returns a kernel that computes each element of a matrix product at its own grid point. The `unused` elements of
    /// an additional input only raise the memory limit of the transpose.
    fn matrix_product_definition(left: &Array, right: &Array, unused: usize) -> KernelDefinition {
        #[kernel(crate = "crate", grid(i = left.shape()[0], j = right.shape()[1]))]
        fn matrix_product(
            #[input(data_type = F32, rank = 2, block = [1, left.shape()[1]], index = [i, 0])] left: &Array,
            #[input(data_type = F32, rank = 2, block = [right.shape()[0], 1], index = [0, j])] right: &Array,
            #[input(data_type = F32, rank = 1)] unused: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [1, 1], index = [i, j])]
            y: &mut Array,
        ) {
            y.store(left.load().dot(right.load()));
        }

        let unused = ArrayType::new_static(DataType::F32, [unused]);
        matrix_product::definition(&left.r#type(), &right.r#type(), &unused).unwrap()
    }

    /// Returns a kernel that multiplies the diagonal of a 2x3 matrix with each element of a vector.
    fn diagonal_definition(count: usize) -> Result<KernelDefinition, KernelError> {
        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn diagonal(
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [i, i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, w.shape()[0]], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            y.store(x.load() * w.load().reshape([1, 1]));
        }

        let [x, w] = [vec![2, 3], vec![count]].map(|shape| ArrayType::new_static(DataType::F32, shape));
        diagonal::definition(&x, &w)
    }

    /// Returns the cotangent of the given input of a kernel that is linear in it. For each element of the input, this
    /// evaluates the kernel with a one in its place and zeros in place of the others.
    fn linear_cotangent(definition: &KernelDefinition, input: usize, inputs: &[Array], cotangent: &Array) -> Array {
        let shape = inputs[input].r#type().static_shape().unwrap().dimensions().to_vec();
        let count = shape.iter().product();
        let cotangent = cotangent.elements::<f32>().unwrap();
        let elements = (0..count).map(|index| {
            let mut elements = vec![0f32; count];
            elements[index] = 1.;
            let mut inputs = inputs.to_vec();
            inputs[input] = Array::vector(elements).unwrap().reshape(shape.clone()).unwrap();
            let outputs = definition.interpret(inputs, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS).unwrap();
            outputs[0].elements::<f32>().unwrap().iter().zip(&cotangent).map(|(left, right)| left * right).sum()
        });

        Array::vector(elements.collect::<Vec<f32>>()).unwrap().reshape(shape.clone()).unwrap()
    }

    #[test]
    fn test_kernel_operation_transpose_rejects_body_operation() {
        let operation = KernelOperation::from(ScratchOperation::new(ArrayType::scalar(DataType::F32), 4).unwrap());
        let mut context = TranspositionContext::new(TracingContext::<ArrayIrValue<Array>, KernelOperation>::new());
        assert_eq!(
            operation.transpose(&mut context, &EmptyRegionDriver, &[], &[], &[]),
            Err(DifferentiationError::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel operation `{}` must be transposed through its complete kernel call",
                    operation.name(),
                ),
            })),
        );
    }

    #[test]
    fn test_kernel_transpose_definitions() {
        // The partial cotangents of both inputs have 256 elements. They are too large unless the transpose has another
        // large array, and then each of them is accumulated along a sequential axis.
        let left = integer_matrix([8, 4], 1);
        let right = integer_matrix([4, 8], 5);
        for (unused, expected) in
            [(1, vec![[Sequential, Parallel], [Parallel, Sequential]]), (1000, vec![[Parallel, Parallel]])]
        {
            let definition = matrix_product_definition(&left, &right, unused);
            let transpose = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
            let grids = transpose.definitions().iter().map(|definition| definition.operation().grid().axes());
            let executions = grids.map(|axes| axes.iter().map(|axis| axis.execution()).collect::<Vec<_>>());
            assert_eq!(executions.collect::<Vec<_>>(), expected);

            let inputs = [left.clone(), right.clone(), Array::vector(vec![0f32; unused]).unwrap()];
            let cotangent = integer_matrix([8, 8], 3);
            let expected = [0, 1].map(|input| linear_cotangent(&definition, input, &inputs, &cotangent));
            assert_eq!(transpose.interpret([&inputs[..], &[cotangent]].concat(), 64), Ok(expected.to_vec()));
        }
    }

    #[test]
    fn test_kernel_transpose_apply() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let vector = |values: Vec<f32>| ArrayIrValue::Array(Array::vector(values).unwrap());
        let scalar = |value: f32| ArrayIrValue::Array(Array::scalar(value).unwrap());
        for (x, cotangent, weight_cotangent, x_cotangent, call_count) in [
            (vec![1f32, 2., 3.], vec![1f32, 10., 100.], 321f32, vec![2f32, 20., 200.], 1),
            (vec![], vec![], 0., vec![], 0),
        ] {
            let definition = weighted_definition(x.len());
            let transpose = definition.verify().unwrap().pullback(&[1, 0], &[0]).unwrap();
            let mut calls = Vec::new();
            let outputs =
                transpose.apply(&context, &[scalar(2.), vector(x), vector(cotangent)], |definition, inputs| {
                    calls.push(definition.semantic_key().unwrap());
                    let inputs = inputs.iter().map(|input| match input {
                        ArrayIrValue::Array(array) => array.clone(),
                        _ => unreachable!(),
                    });
                    let outputs =
                        definition.interpret(inputs.collect(), DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS)?;
                    Ok(outputs.into_iter().map(ArrayIrValue::Array).collect())
                });
            assert_eq!(outputs, Ok(vec![vector(x_cotangent), scalar(weight_cotangent)]));
            let keys = transpose.definitions().iter().map(|definition| definition.semantic_key().unwrap());
            assert_eq!(calls, keys.take(call_count).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_kernel_transpose_apply_staged() {
        #[kernel(crate = "crate", grid(i = 2, j = 2))]
        fn scaled(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, 2], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            let tiles = x.tiles([1]);
            y.store(((tiles.load([i]) + tiles.load([i + 1])) * w.load()).reshape([1, 1]));
        }

        // The kernel returns a block for each of the two tiles and each `j`. Both windows miss an element of `x`, so it
        // adds to two arrays of zeros.
        let [x, w] = [3, 2].map(|size| ArrayType::new_static(DataType::F32, [size]));
        let definition = scaled::definition(&x, &w).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        let types = [w, ArrayType::new_static(DataType::F32, [2, 2])].map(ArrayIrType::Array);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<Tracer<TracingContext<ArrayIrValue<Array>, KernelOperation>>>| {
                let context = inputs[0].context().clone();
                transpose.apply(&context, &inputs, |definition, inputs| context.call_kernel(definition, inputs))
            },
            types.to_vec(),
        )
        .unwrap();
        let signature = "lambda %0:ref<f32[1]>, %1:ref<f32[1, 1]>, %2:ref<f32[1, 1]>, %3:ref<f32[1, 1]>, \
                         %4:dimension<program_0 ∈ [0, 2)>, %5:dimension<program_1 ∈ [0, 2)> .";
        assert_eq!(
            program.to_string(),
            formatdoc! {r#"
                lambda %0:f32[2], %1:f32[2, 2] .
                let %2:f32[2, 3] = zero [type=f32[2, 3]]
                    %3:f32[2, 3] = zero [type=f32[2, 3]]
                    %4:f32[2, 3], %5:f32[2, 3] = kernel_call [
                        grid=["i"=2:parallel, "j"=2:parallel],
                        identities=[0, 1, 2, 3, 4, 2, 3, 5, 6, 0, 1, 0, 1, 7],
                        identity_0_bounds=[0, 2),
                        identity_1_bounds=[0, 2),
                        identity_2_bounds=[0, 2),
                        identity_3_bounds=[0, 2),
                        identity_4_bounds=[0, 2),
                        identity_5_bounds=[0, 2),
                        identity_6_bounds=[0, 2),
                        identity_7_bounds=[1, 3),
                        parameter_0=read-only f32[2] [1] InBounds,
                        mapping_0={{
                            lambda %0:dimension<i ∈ [0, 2)>, %1:dimension<j ∈ [0, 2)> .
                            let %2:dimension<1> = const 1
                                %3:dimension<j * 1 ∈ [0, 2)> = dimension_mul %1 %2
                            in (%3)
                        }},
                        parameter_1=read-only f32[2, 2] [1, 1] InBounds,
                        mapping_1={{
                            lambda %0:dimension<i ∈ [0, 2)>, %1:dimension<j ∈ [0, 2)> .
                            let %2:dimension<1> = const 1
                                %3:dimension<i * 1 ∈ [0, 2)> = dimension_mul %0 %2
                                %4:dimension<1> = const 1
                                %5:dimension<j * 1 ∈ [0, 2)> = dimension_mul %1 %4
                            in (%3, %5)
                        }},
                        parameter_2=read-write f32[2, 3] [1, 1] InBounds,
                        mapping_2={{
                            lambda %0:dimension<program_0 ∈ [0, 2)>, %1:dimension<program_1 ∈ [0, 2)> .
                            in (%1, %0)
                        }},
                        parameter_3=read-write f32[2, 3] [1, 1] InBounds,
                        mapping_3={{
                            lambda %0:dimension<program_0 ∈ [0, 2)>, %1:dimension<program_1 ∈ [0, 2)> .
                            let %2:dimension<1> = const 1
                                %3:dimension<program_0 + 1 ∈ [1, 3)> = dimension_add %0 %2
                            in (%1, %3)
                        }},
                    ] %0 %1 %2 %3 [
                        body={{
                            {signature}
                            let %6:f32[1, 1] = reference_read %1
                                %7:f32[1] = reference_read %0
                                %8:f32[1] = reshape [shape=[1]] %6
                                %9:f32[1] = mul %7 %8
                                %10:f32[1] = reference_read [transforms=[index(axis=0, index=0)]] %2
                                %11:f32[1] = add %10 %9
                                () = reference_write [transforms=[index(axis=0, index=0)]] %2 %11
                                %12:f32[1] = reference_read [transforms=[index(axis=0, index=0)]] %3
                                %13:f32[1] = add %12 %9
                                () = reference_write [transforms=[index(axis=0, index=0)]] %3 %13
                            in ()
                        }},
                    ]
                    %6:f32[3] = reduce [kind=sum, axes=[0]] %4
                    %7:f32[3] = reduce [kind=sum, axes=[0]] %5
                    %8:f32[3] = add %6 %7
                in (%8)"#},
        );
    }

    #[test]
    fn test_kernel_transpose_inline() {
        #[kernel(crate = "crate")]
        fn square(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] y: &mut Array,
        ) {
            let value = x.load();
            y.store(value * value);
        }

        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let vector = |values: Vec<f32>| ArrayIrValue::Array(Array::vector(values).unwrap());
        let definition = square::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let inputs = [vector(vec![2., 3.]), vector(vec![5., 7.])];
        assert_eq!(transpose.inline(&context, &inputs), Ok(vec![vector(vec![20., 42.])]));

        // Even an empty grid would initialize the result instead of evaluating its body once.
        for count in [0, 2] {
            let definition = weighted_definition(count);
            let transpose = definition.verify().unwrap().pullback(&[1], &[0]).unwrap();
            assert!(matches!(transpose.inline(&context, &[]), Err(ProgramError::UnsupportedOperation { .. })));
        }
    }

    #[test]
    fn test_kernel_transpose_inline_for_accumulation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let matrix = |value: f32| Array::matrix(1, 1, vec![value]).unwrap();
        let half = |value| matrix(value).converted_to(DataType::BF16).unwrap();
        let x = half(1.);
        let y = half(1.0078125);
        let definition = half_product_definition();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();

        // The seed rounds to 1 + 2^-7 in both cases. Only the wide result preserves the 2^-14 term of its square.
        let inputs = [x, y, matrix(1.008)].map(ArrayIrValue::Array);
        assert_eq!(transpose.inline(&context, &inputs), Ok(vec![ArrayIrValue::Array(half(1.015625))]));
        let expected = matrix(1.0078125 * 1.0078125);
        assert_eq!(transpose.inline_for_accumulation(&context, &inputs), Ok(vec![ArrayIrValue::Array(expected)]));
    }

    #[test]
    fn test_kernel_transpose_interpret() {
        #[kernel(crate = "crate", grid(i = x.shape()[0], j = x.shape()[1]))]
        fn scaled(
            #[input(data_type = F32, rank = 0)] scale: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [i, j])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0], x.shape()[1]], block = [1, 1], index = [i, j])]
            y: &mut Array,
        ) {
            y.store(x.load() * scale.load().broadcast([1, 1], []));
        }

        // One kernel computes the cotangents of an input that all grid points share and of one that none share.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = scaled::definition(&scalar, &ArrayType::new_static(DataType::F32, [2, 3])).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
        assert_eq!(transpose.definitions().len(), 1);
        let x = Array::vector(vec![1f32, 2., 3., 4., 5., 6.]).unwrap().reshape([2, 3]).unwrap();
        let cotangent = Array::vector(vec![1f32, 10., 100., 1., 10., 100.]).unwrap().reshape([2, 3]).unwrap();
        let expected = Array::vector(vec![2f32, 20., 200., 2., 20., 200.]).unwrap().reshape([2, 3]).unwrap();
        assert_eq!(
            transpose.interpret(vec![Array::scalar(2f32).unwrap(), x, cotangent], 6),
            Ok(vec![Array::scalar(975f32).unwrap(), expected]),
        );

        // The kernel checks the inputs, so a transpose without any kernel ignores them.
        assert!(matches!(
            transpose.interpret(vec![], 6),
            Err(ProgramError::Type(error))
                if error.to_string().contains("input types do not match its logical signature"),
        ));
        assert_eq!(definition.verify().unwrap().pullback(&[], &[0]).unwrap().interpret(vec![], 6), Ok(vec![]));
    }

    #[test]
    fn test_kernel_definition_inline_pullback_for_accumulation() {
        let definition = half_product_definition();
        let mut types = definition.operation().input_types();
        types.extend(definition.operation().output_types());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<Tracer<_>>| {
                let [x, y, seed] = inputs.try_into().unwrap();
                let (x, y, seed) = (x.into_projected()?, y.into_projected()?, seed.into_projected()?);
                let [dy, dx] = definition.inline_pullback_for_accumulation(&[&x, &y], [1, 0], &[(0, &seed)], &[])?;
                Ok((Tracer::from_projected(dy), Tracer::from_projected(dx)))
            },
            types,
        )
        .unwrap();

        // The seed rounds to BF16 before the products. Both cotangents retain their F32 precision.
        let matrix = |value: f32| Array::matrix(1, 1, vec![value]).unwrap();
        let x = matrix(2.).converted_to(DataType::BF16).unwrap();
        let y = matrix(1.0078125).converted_to(DataType::BF16).unwrap();
        let inputs = vec![x, y, matrix(1.008)].into_iter().map(ArrayIrValue::Array).collect();
        assert_eq!(
            program.interpret(inputs),
            Ok((ArrayIrValue::Array(matrix(2. * 1.0078125)), ArrayIrValue::Array(matrix(1.0078125 * 1.0078125)))),
        );
    }

    #[test]
    fn test_kernel_definition_inline_pullback_for_accumulation_saved_outputs() {
        #[kernel(crate = "crate")]
        fn weighted(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[output(data_type = F32, shape = [])] weight: &mut Array,
            #[output(data_type = F32, shape = [])] product: &mut Array,
        ) {
            let w = x.load().exp();
            weight.store(w);
            product.store(w * y.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = weighted::definition(&scalar, &scalar).unwrap();
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<Tracer<_>>| {
                let tiles = inputs.into_iter().map(ValueProjection::into_projected).collect::<Result<Vec<_>, _>>()?;
                let [x, y, weight, dw, dp] = tiles.try_into().unwrap();
                let [dx, dy] = definition.inline_pullback_for_accumulation(
                    &[&x, &y],
                    [0, 1],
                    &[(1, &dp), (0, &dw)],
                    &[(0, &weight)],
                )?;
                Ok((Tracer::from_projected(dx), Tracer::from_projected(dy)))
            },
            vec![ArrayIrType::Array(scalar); 5],
        )
        .unwrap();

        // The weight has a seed of its own and its saved value replaces the exponential in the pullback.
        assert!(!program.instructions().iter().any(|instruction| matches!(
            instruction.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Exp(_))),
        )));

        // At x = 0, dx = exp(x) * (dw + y * dp) and dy = exp(x) * dp.
        let scalar = |value: f32| ArrayIrValue::Array(Array::scalar(value).unwrap());
        let inputs = [0., 3., 1., 7., 5.].map(scalar).to_vec();
        assert_eq!(program.interpret(inputs), Ok((scalar(22.), scalar(5.))));
    }

    #[test]
    fn test_kernel_definition_inline_pullback_for_accumulation_invalid_selections() {
        let definition = half_product_definition();
        let context = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let x = context.input(ArrayType::new_static(DataType::BF16, [1, 1]).into()).into_projected().unwrap();
        let z = context.input(ArrayType::new_static(DataType::F32, [1, 1]).into()).into_projected().unwrap();
        let primals = [&x, &x];
        let seed = [(0, &z)];
        assert!(matches!(definition.inline_pullback_for_accumulation(&primals, [], &seed, &[]), Ok([])));

        let invalid = |selection: &str| {
            ProgramError::custom(KernelTransformError::Unsupported {
                message: format!("invalid or repeated kernel differentiation {selection}"),
            })
        };
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [2], &seed, &[]).unwrap_err(),
            invalid("input 2")
        );
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [1, 1], &seed, &[]).unwrap_err(),
            invalid("input 1")
        );
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [0], &[(1, &z)], &[]).unwrap_err(),
            invalid("output 1")
        );
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [0], &[(0, &z); 2], &[]).unwrap_err(),
            invalid("output 0")
        );
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [0], &seed, &[(1, &z)]).unwrap_err(),
            invalid("saved output 1")
        );
        assert_eq!(
            definition.inline_pullback_for_accumulation(&primals, [0], &seed, &[(0, &z); 2]).unwrap_err(),
            invalid("saved output 0")
        );

        let copy = scalar_copy_definition();
        let i = context.input(ArrayType::scalar(DataType::I32).into()).into_projected().unwrap();
        assert!(matches!(
            copy.inline_pullback_for_accumulation(&[&i], [0], &[], &[]),
            Err(ProgramError::InvalidArgument { message }) if message == "kernel input 0 has no cotangent",
        ));
        assert!(matches!(
            copy.inline_pullback_for_accumulation(&[&i], [], &[(0, &i)], &[]),
            Err(ProgramError::InvalidArgument { message }) if message == "kernel output 0 has no cotangent",
        ));
    }

    #[test]
    fn test_kernel_definition_inline_pullback_for_accumulation_invalid_tiles() {
        let definition = half_product_definition();
        let context = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let x = context.input(ArrayType::new_static(DataType::BF16, [1, 1]).into()).into_projected().unwrap();
        let z = context.input(ArrayType::new_static(DataType::F32, [1, 1]).into()).into_projected().unwrap();
        let scalar = context.input(ArrayType::scalar(DataType::F32).into()).into_projected().unwrap();
        let seed = [(0, &z)];
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[], [0], &seed, &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == "inlining a pullback requires at least one primal tile",
        ));
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[&x], [0], &seed, &[]),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
        ));
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[&x, &z], [0], &seed, &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected input 1 to have type `bf16[1, 1]`, got `f32[1, 1]`",
        ));
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[&x, &x], [0], &seed, &[(0, &scalar)]),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected saved output 0 to have type `f32[1, 1]`, got `f32[]`",
        ));
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[&x, &x], [0], &[(0, &x)], &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected seed for output 0 to have type `f32[1, 1]`, got `bf16[1, 1]`",
        ));
        assert!(matches!(
            definition.inline_pullback_for_accumulation(&[&x, &x], [], &[(0, &scalar)], &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected seed for output 0 to have type `f32[1, 1]`, got `f32[]`",
        ));
        let vector = context.input(ArrayType::new_static(DataType::F32, [2]).into()).into_projected().unwrap();
        assert!(matches!(
            weighted_definition(2).inline_pullback_for_accumulation(&[&scalar, &vector], [1], &[(0, &vector)], &[]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "inlining a kernel transpose requires a single pure program over whole arrays",
        ));
    }

    #[test]
    fn test_kernel_definition_transposed() {
        #[kernel(crate = "crate", grid(i = x.shape()[0], j = w.shape()[0]))]
        fn outer_product(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0], w.shape()[0]], block = [1, 1], index = [i, j])]
            y: &mut Array,
        ) {
            y.store(x.load().reshape([1, 1]) * w.load().reshape([1, 1]));
        }

        // Every column of the grid stores its own cotangent of `x`, and every row its own cotangent of `w`.
        let definition = outer_product::definition(
            &ArrayType::new_static(DataType::F32, [2]),
            &ArrayType::new_static(DataType::F32, [3]),
        )
        .unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            pullback.operation().parameter_output_types().cloned().collect::<Vec<_>>(),
            vec![ArrayType::new_static(DataType::F32, [3, 2]), ArrayType::new_static(DataType::F32, [2, 3])],
        );
        let vector = |values: &[f32]| Array::vector(values.to_vec()).unwrap();
        let x = vector(&[2., 3.]);
        let w = vector(&[3., 5., 7.]);
        let cotangent = vector(&[1., 10., 100., 2., 20., 200.]).reshape([2, 3]).unwrap();
        let inputs = vec![x, w, cotangent];
        assert_eq!(transpose.interpret(inputs.clone(), 6), Ok(vec![vector(&[753., 1506.]), vector(&[8., 80., 800.])]));

        // The kernel returns `w[j] * c[i, j]` and `x[i] * c[i, j]`. Transposing it for the cotangents `u` and `v` gives
        // `sum_j v[i, j] * c[i, j]`, `sum_i u[j, i] * c[i, j]` and `u[j, i] * w[j] + v[i, j] * x[i]`.
        let second = pullback.verify().unwrap().pullback(&[0, 1, 2], &[0, 1]).unwrap();
        let u = vector(&[1., 2., 3., 4., 5., 6.]).reshape([3, 2]).unwrap();
        let v = vector(&[1., 0., 2., 0., 1., 3.]).reshape([2, 3]).unwrap();
        assert_eq!(
            second.interpret([inputs, vec![u, v]].concat(), 6),
            Ok(vec![
                vector(&[201., 620.]),
                vector(&[5., 110., 1700.]),
                vector(&[5., 15., 39., 6., 23., 51.]).reshape([2, 3]).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_kernel_definition_transposed_shared_windows() {
        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn tiled(
            #[input(data_type = F32, rank = 1, block = [4], index = [i], boundary = masked)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, w.shape()[0]], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            y.store((x.load_or(0.0).sum([0]).broadcast([1], []) * w.load()).reshape([1, 1]));
        }

        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn prefix(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, w.shape()[0]], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            y.store((x.load().sum([0]).broadcast([1], []) * w.load()).reshape([1, 1]));
        }

        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn neighbors(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, w.shape()[0]], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            let tiles = x.tiles([4]).pad(0.0);
            let sum = (tiles.load([i]) + tiles.load([i + 1]) * 3.0).sum([0]);
            y.store((sum.broadcast([1], []) * w.load()).reshape([1, 1]));
        }

        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn column(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [2, w.shape()[0]], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            let tiles = x.tiles([1, 1]);
            y.store(tiles.load([i, 1]) * w.load().reshape([1, 1]));
        }

        // Every kernel shares the windows of `x` along `j`. A window of `x` can also be partly outside of the array,
        // miss some elements, or have a mapping for which verification does not recognize a carry axis. The latter two
        // require zeros from the caller. Leading axes of the partial cotangents need too much memory for a larger `w`.
        let [write_only, read_write] = [KernelParameterAccess::WriteOnly, KernelParameterAccess::ReadWrite];
        for (count, is_carried) in [(2, false), (8, true)] {
            let vector = Array::vector(vec![0f32; 6]).unwrap();
            let matrix = integer_matrix([2, 3], 0);
            let w = Array::vector((1..=count).map(|value| value as f32).collect::<Vec<_>>()).unwrap();
            let w_type = w.r#type().into_owned();
            for (x, definition, accesses) in [
                (&vector, tiled::definition(&vector.r#type(), &w_type), vec![write_only]),
                (&vector, prefix::definition(&vector.r#type(), &w_type), vec![read_write]),
                (&vector, neighbors::definition(&vector.r#type(), &w_type), vec![write_only, read_write]),
                (&matrix, column::definition(&matrix.r#type(), &w_type), vec![read_write]),
                (&matrix, diagonal_definition(count), vec![read_write]),
            ] {
                let definition = definition.unwrap();
                let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
                let [kernel] = transpose.definitions() else { panic!("expected a single kernel") };
                let execution = kernel.operation().grid().axes()[1].execution();
                assert_eq!(execution, if is_carried { Sequential } else { Parallel });
                let outputs = &kernel.operation().parameters()[2..];
                assert_eq!(outputs.iter().map(KernelParameter::access).collect::<Vec<_>>(), accesses);
                let leading_axis_count = if is_carried { 0 } else { 1 };
                assert!(outputs.iter().all(|output| output.r#type().rank() == x.r#type().rank() + leading_axis_count));

                let cotangent = integer_matrix([2, count], 1);
                let expected = linear_cotangent(&definition, 0, &[x.clone(), w.clone()], &cotangent);
                assert_eq!(transpose.interpret(vec![w.clone(), cotangent], 2 * count), Ok(vec![expected]));
            }
        }
    }

    #[test]
    fn test_kernel_definition_transposed_carry_axis() {
        // The first step along the carry axis stores zeros, which the caller therefore does not supply.
        let definition = matrix_product_definition(&integer_matrix([8, 4], 0), &integer_matrix([4, 8], 0), 1);
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let pullback = &transpose.definitions()[0];
        let signature = "lambda %0:ref<f32[1, 4]>, %1:ref<f32[4, 1]>, %2:ref<f32[1]>, %3:ref<f32[1, 1]>, \
                         %4:ref<f32[1, 4]>, %5:dimension<program_0 ∈ [0, 8)>, %6:dimension<program_1 ∈ [0, 8)> .";
        assert_eq!(
            pullback.body().to_string(),
            formatdoc! {"
                {signature}
                let %7:f32[1, 1] = reference_read %3
                    %8:f32[4, 1] = reference_read %1
                    %9:f32[1, 4] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                    ] %7 %8
                    %10:dimension<0> = const 0
                    %11:bool[] = compare [direction=Equal] %6 %10
                    () = condition %11 %4 [
                        true={{
                            lambda %0:ref<f32[1, 4]> .
                            let %1:f32[1, 4] = zero [type=f32[1, 4]]
                                () = reference_write %0 %1
                            in ()
                        }},
                        false={{
                            lambda %0:ref<f32[1, 4]> .
                            in ()
                        }},
                    ]
                    %12:f32[1, 4] = reference_read %4
                    %13:f32[1, 4] = add %12 %9
                    () = reference_write %4 %13
                in ()"},
        );

        // Verification does not recognize the carry axis of a diagonal, so the kernel adds to zeros from the caller.
        let transpose = diagonal_definition(8).unwrap().verify().unwrap().transpose(&[0], &[0]).unwrap();
        let signature = "lambda %0:ref<f32[1]>, %1:ref<f32[1, 1]>, %2:ref<f32[1, 1]>, \
                         %3:dimension<program_0 ∈ [0, 2)>, %4:dimension<program_1 ∈ [0, 8)> .";
        assert_eq!(
            transpose.definitions()[0].body().to_string(),
            formatdoc! {"
                {signature}
                let %5:f32[1, 1] = reference_read %1
                    %6:f32[1] = reference_read %0
                    %7:f32[1, 1] = reshape [shape=[1, 1]] %6
                    %8:f32[1, 1] = mul %7 %5
                    %9:f32[1, 1] = reference_read %2
                    %10:f32[1, 1] = add %9 %8
                    () = reference_write %2 %10
                in ()"},
        );
    }

    #[test]
    fn test_kernel_definition_transposed_tile_updates_with_distinct_carry_axes() {
        #[kernel(crate = "crate", grid(i = 4, j = 4))]
        fn sums(
            #[input(data_type = F32, rank = 2, block = [1, 4], index = [i, 0])] x: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 4], index = [j, 0])] y: &Array,
            #[input(data_type = F32, rank = 1)] z: &Array,
            #[output(data_type = F32, shape = [4, 4], block = [1, 1], index = [i, j])] output: &mut Array,
        ) {
            let rows = (x.load() + y.load()).sum([0, 1]);
            let tiles = z.tiles([1]).pad(0.0);
            let mut sum = 0.0f32;
            let mut step = 0u32;
            #[bound(2)]
            while step < 2u32 {
                sum += rows + tiles.load([step]).reshape([]);
                step += 1u32;
            }
            output.store(sum.reshape([1, 1]));
        }

        // Separate copies along either axis would take 64 elements, more than the 50 elements of the call. Both
        // kernels need the loop, but only one writes the cotangent of z and neither needs an array of slice updates.
        let matrix = ArrayType::new_static(DataType::F32, [4, 4]);
        let definition = sums::definition(&matrix, &matrix, &ArrayType::new_static(DataType::F32, [2])).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0, 1, 2], &[0]).unwrap();
        assert_eq!(transpose.definitions().len(), 2);
        for kernel in transpose.definitions() {
            assert!(!kernel.body().entry_region_ref().instructions_in_closure().any(|(_, step)| {
                matches!(
                    step.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)))
                )
            }));
        }
        let seed = Array::from_elements(matrix.clone(), &[1f32; 16]).unwrap();
        let rows = Array::from_elements(matrix, &[8f32; 16]).unwrap();
        assert_eq!(
            transpose.interpret(vec![seed], 16),
            Ok(vec![rows.clone(), rows, Array::vector(vec![16f32; 2]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_transposed_carry_and_leading_axes() {
        #[kernel(crate = "crate", grid(i = w.shape()[0], j = w.shape()[1]))]
        fn weighted_sum(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [i, j])] w: &Array,
            #[output(data_type = F32, shape = [w.shape()[0], w.shape()[1]], block = [1, 1], index = [i, j])]
            y: &mut Array,
        ) {
            y.store((x.load() * x.load()).sum([0]).broadcast([1, 1], []) * w.load());
        }

        // The cotangent of `x` is accumulated along the larger axis and has a leading axis for the other one.
        let definition =
            weighted_sum::definition(&ArrayType::new_static(DataType::F32, [16]), &integer_matrix([2, 5], 0).r#type())
                .unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        let executions = pullback.operation().grid().axes().iter().map(|axis| axis.execution());
        assert_eq!(executions.collect::<Vec<_>>(), [Parallel, Sequential]);
        assert_eq!(
            pullback.operation().parameter_output_types().collect::<Vec<_>>(),
            vec![&ArrayType::new_static(DataType::F32, [2, 16])],
        );
        let x = (0..16).map(|index| index as f32).collect::<Vec<_>>();
        let w = Array::vector((1..=10).map(|value| value as f32).collect::<Vec<_>>()).unwrap();
        let cotangent = Array::vector(vec![1f32, -1., 2., 0., 3., 1., 0., 0., 2., -1.]).unwrap();
        let [w, cotangent] = [w, cotangent].map(|matrix| matrix.reshape([2, 5]).unwrap());
        let expected = x.iter().map(|x| 2. * x * 34.).collect::<Vec<_>>();
        let inputs = vec![Array::vector(x).unwrap(), w, cotangent];
        assert_eq!(transpose.interpret(inputs, 10), Ok(vec![Array::vector(expected).unwrap()]));

        // The carry axis can take only one of the axes. Even then, the partial cotangent is too large.
        let definition =
            weighted_sum::definition(&ArrayType::new_static(DataType::F32, [17]), &integer_matrix([4, 4], 0).r#type())
                .unwrap();
        assert_eq!(
            definition.verify().unwrap().pullback(&[0], &[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "a kernel cannot be transposed with respect to input 0 of type `f32[17]` because the grid \
                          points along the axes [0, 1] with extents [4, 4] may share elements of it, and a separate \
                          cotangent of 68 bytes for each of them would exceed the 264 bytes of all arrays of the \
                          transpose, so load the parts of an overlapping window as separate tiles to avoid this"
                    .to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_definition_transposed_overlapping_windows() {
        #[kernel(crate = "crate", grid(i = sequential(x.shape()[0] - 1)))]
        fn neighbors(
            #[input(data_type = F32, rank = 1, block = [2], start = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0] - 1], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.slice([0..1]).load() * x.slice([1..2]).load());
        }

        // The steps of the grid read overlapping windows, so each of them stores its own cotangent of `x`.
        let definition = neighbors::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let inputs = [vec![2f32, 3., 5.], vec![1., 10.]].map(|values| Array::vector(values).unwrap());
        assert_eq!(transpose.interpret(inputs.to_vec(), 2), Ok(vec![Array::vector(vec![3f32, 52., 30.]).unwrap()]));

        // A carry axis requires equal windows, so there is no alternative to the partial cotangents.
        let definition = neighbors::definition(&ArrayType::new_static(DataType::F32, [6])).unwrap();
        assert_eq!(
            definition.verify().unwrap().pullback(&[0], &[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "a kernel cannot be transposed with respect to input 0 of type `f32[6]` because the grid \
                          points along the axes [0] with extents [5] may share elements of it, and a separate \
                          cotangent of 24 bytes for each of them would exceed the 68 bytes of all arrays of the \
                          transpose, so load the parts of an overlapping window as separate tiles to avoid this"
                    .to_owned(),
            },
        );

        #[kernel(crate = "crate", grid(i = 2, j = 2))]
        fn corners(
            #[input(data_type = F32, rank = 2, block = [2, 2], start = [i, j])] x: &Array,
            #[input(data_type = F32, rank = 1)] unused: &Array,
            #[output(data_type = F32, shape = [2, 2], block = [1, 1], index = [i, j])] y: &mut Array,
        ) {
            y.store(x.load().sum([0, 1]).reshape([1, 1]));
        }

        // The windows overlap along both axes, so the cotangent has a leading axis for each of them.
        let inputs = [integer_matrix([3, 3], 0), Array::vector(vec![0f32; 100]).unwrap()];
        let definition = corners::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        assert_eq!(
            transpose.definitions()[0].operation().parameter_output_types().collect::<Vec<_>>(),
            vec![&ArrayType::new_static(DataType::F32, [2, 2, 3, 3])],
        );
        let cotangent = Array::vector(vec![1f32, 10., 100., 1000.]).unwrap().reshape([2, 2]).unwrap();
        let expected = Array::vector(vec![1f32, 11., 10., 101., 1111., 1010., 100., 1100., 1000.]).unwrap();
        assert_eq!(
            transpose.interpret([&inputs[..], &[cotangent]].concat(), 4),
            Ok(vec![expected.reshape([3, 3]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_transposed_several_windows() {
        #[kernel(crate = "crate", grid(i = x.shape()[0].div_ceil(2)))]
        fn neighbors(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [2], index = [i], boundary = masked)]
            y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(0.0);
            y.store(tiles.load([i]) * 2.0 + tiles.load([i + 1]) * tiles.load([i]));
        }

        // Every grid point stores the cotangents of two tiles. No grid point stores the first tile through the second
        // window, so that window adds to zeros.
        let definition = neighbors::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap();
        let verified = definition.verify().unwrap();
        let transpose = verified.pullback(&[0], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            pullback.operation().parameters().iter().map(KernelParameter::access).collect::<Vec<_>>(),
            vec![
                KernelParameterAccess::ReadOnly,
                KernelParameterAccess::ReadOnly,
                KernelParameterAccess::WriteOnly,
                KernelParameterAccess::ReadWrite,
            ],
        );
        let x = Array::vector(vec![1f32, 2., 3., 4., 5.]).unwrap();
        let cotangent = Array::vector(vec![1f32, 10., 100., 1000., 10000.]).unwrap();
        assert_eq!(
            transpose.interpret(vec![x.clone(), cotangent], 3),
            Ok(vec![Array::vector(vec![5f32, 60., 701., 2020., 20300.]).unwrap()]),
        );

        // The pushforward takes the whole array only once and loads both tiles from it.
        let pushforward = verified.pushforward(&[0]).unwrap();
        let tangent = Array::vector(vec![1f32, 0., 1., 0., 0.]).unwrap();
        assert_eq!(
            pushforward.interpret(vec![x, tangent], 3),
            Ok(vec![Array::vector(vec![6f32, 0., 7., 0., 0.]).unwrap()]),
        );

        #[kernel(crate = "crate", grid(i = x.shape()[0]))]
        fn swapped(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([1]).pad(0.0);
            y.store(tiles.load([i]) + tiles.load([x.shape()[0] - 1 - i]) * 10.0 + tiles.load([i + 1]) * 100.0);
        }

        // The windows of the second tile cover the whole array, but only an enumeration of the grid can prove that. It
        // becomes a read-write output together with the one of the third tile, which is incomplete.
        let definition = swapped::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        let [kernel] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            kernel.operation().parameters().iter().map(KernelParameter::access).collect::<Vec<_>>(),
            vec![
                KernelParameterAccess::ReadOnly,
                KernelParameterAccess::WriteOnly,
                KernelParameterAccess::ReadWrite,
                KernelParameterAccess::ReadWrite,
            ],
        );
        assert_eq!(
            transpose.interpret(vec![Array::vector(vec![1f32, 2., 3.]).unwrap()], 3),
            Ok(vec![Array::vector(vec![31f32, 122., 213.]).unwrap()]),
        );
    }

    #[test]
    fn test_kernel_definition_transposed_joined_tiles() {
        #[kernel(crate = "crate", requires = left.shape()[1] == right.shape()[0])]
        fn matrix_product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [2, 2], boundary = masked)]
            y: &mut Array,
        ) {
            let [row, column] = y.tile_index();
            let left_tiles = left.tiles([2, 2]).pad(0.0);
            let right_tiles = right.tiles([2, 2]).pad(0.0);
            let mut total = zeros::<f32>([2, 2]);
            #[unroll]
            for index in 0..left.shape()[1].div_ceil(2) {
                total += left_tiles.load([row, index]).dot::<f32>(right_tiles.load([index, column]));
            }
            y.store(total);
        }

        // The tiles along the depth share a window, which extends past the last of the five elements.
        let inputs = [integer_matrix([3, 5], 1), integer_matrix([5, 4], 5)];
        let cotangent = integer_matrix([3, 4], 3);
        let definition = matrix_product::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[1], &[0]).unwrap();
        let signature = "lambda %0:ref<f32[3, 5]>, %1:ref<f32[6, 2]>, %2:ref<f32[2, 2]>, %3:ref<f32[1, 6, 2]>, \
                         %4:dimension<program_0 ∈ [0, 2)>, %5:dimension<program_1 ∈ [0, 2)> .";
        assert_eq!(
            transpose.definitions()[0].body().to_string(),
            formatdoc! {"
                {signature}
                let %6:dimension<2> = const 2
                    %7:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %4 %6
                    %8:dimension<2> = const 2
                    %9:dimension<2> = const 2
                    %10:dimension<4> = dimension_mul %8 %9
                    %11:f32[] = const 0.0
                    %12:f32[2, 2] = tile_load [block_shape=[2, 2], boundary=Masked] %0 %7 %10 %11
                    %13:bool[] = constant [value=true]
                    %14:bool[2, 2] = broadcast [output_type=bool[2, 2], output_axes=[]] %13
                    %15:f32[2, 2] = zero [type=f32[2, 2]]
                    %16:f32[2, 2] = masked_load %2 %14 %15
                    %17:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %12 %16
                    %18:dimension<2> = const 2
                    () = reference_write [transforms=[index(axis=0, index=0), slice(axes=[4:6, 0:2])]] %3 %17
                    %19:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %4 %18
                    %20:dimension<2> = const 2
                    %21:f32[] = const 0.0
                    %22:f32[2, 2] = tile_load [block_shape=[2, 2], boundary=Masked] %0 %19 %20 %21
                    %23:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %22 %16
                    %24:dimension<2> = const 2
                    () = reference_write [transforms=[index(axis=0, index=0), slice(axes=[2:4, 0:2])]] %3 %23
                    %25:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %4 %24
                    %26:dimension<0> = const 0
                    %27:f32[] = const 0.0
                    %28:f32[2, 2] = tile_load [block_shape=[2, 2], boundary=Masked] %0 %25 %26 %27
                    %29:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %28 %16
                    () = reference_write [transforms=[index(axis=0, index=0), slice(axes=[0:2, 0:2])]] %3 %29
                in ()"},
        );

        let transpose = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        let shapes = pullback.operation().parameters().iter().map(|parameter| parameter.mapping().block_shape());
        assert_eq!(shapes.collect::<Vec<_>>(), [&[2, 6][..], &[6, 2], &[2, 2], &[1, 2, 6], &[1, 6, 2]]);
        let expected = [0, 1].map(|input| linear_cotangent(&definition, input, &inputs, &cotangent));
        assert_eq!(transpose.interpret([&inputs[..], &[cotangent]].concat(), 4), Ok(expected.to_vec()));
    }

    #[test]
    fn test_kernel_definition_transposed_slices() {
        #[kernel(crate = "crate")]
        fn repeated(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [2])] y: &mut Array,
        ) {
            let sum = x.slice([0..2]).load() * 2.0 + x.slice([1..3]).load() * 3.0;
            y.store(sum + x.slice([0..2]).load() * 5.0);
        }
        #[kernel(crate = "crate")]
        fn covered(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [2])] y: &mut Array,
        ) {
            y.store(x.slice([1..3]).load() * 3.0 + x.load().sum([0]).broadcast([2], []));
        }
        #[kernel(crate = "crate", grid(i = 2))]
        fn overlapping(
            #[input(data_type = F32, rank = 1, block = [6], start = [i * 4])] x: &Array,
            #[output(data_type = F32, shape = [8], block = [4], index = [i])] y: &mut Array,
        ) {
            y.store(x.slice([0..4]).load() * 2.0 + x.slice([2..6]).load() * 3.0);
        }

        // The slices overlap and leave out the last two elements, so the kernel first stores zeros. It adds a block to
        // the contents only if an earlier block fills some of the same elements.
        let x = |count: usize| ArrayType::new_static(DataType::F32, [count]);
        let definition = repeated::definition(&x(5)).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        assert_eq!(
            transpose.definitions()[0].body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[5]> .
                let %2:f32[2] = reference_read %0
                    %3:f32[] = const 5.0
                    %4:f32[2] = mul %3 %2
                    %5:f32[5] = zero [type=f32[5]]
                    %6:f32[] = const 3.0
                    () = reference_write %1 %5
                    () = reference_write [transforms=[slice(axes=[0:2])]] %1 %4
                    %7:f32[2] = mul %6 %2
                    %8:f32[2] = reference_read [transforms=[slice(axes=[1:3])]] %1
                    %9:f32[2] = add %8 %7
                    %10:f32[] = const 2.0
                    () = reference_write [transforms=[slice(axes=[1:3])]] %1 %9
                    %11:f32[2] = mul %10 %2
                    %12:f32[2] = reference_read [transforms=[slice(axes=[0:2])]] %1
                    %13:f32[2] = add %12 %11
                    () = reference_write [transforms=[slice(axes=[0:2])]] %1 %13
                in ()"},
        );
        let cotangent = Array::vector(vec![1f32, 10.]).unwrap();
        let expected = Array::vector(vec![7f32, 73., 30., 0., 0.]).unwrap();
        assert_eq!(transpose.interpret(vec![cotangent.clone()], 1), Ok(vec![expected]));

        // A block for the whole window comes last here, but the other one leaves some of its elements without a value.
        let definition = covered::definition(&x(4)).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        assert_eq!(
            transpose.definitions()[0].body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[4]> .
                let %2:f32[2] = reference_read %0
                    %3:f32[] = reduce [kind=sum, axes=[0]] %2
                    %4:f32[4] = broadcast [output_type=f32[4], output_axes=[]] %3
                    %5:f32[] = const 3.0
                    () = reference_write %1 %4
                    %6:f32[2] = mul %5 %2
                    %7:f32[2] = reference_read [transforms=[slice(axes=[1:3])]] %1
                    %8:f32[2] = add %7 %6
                    () = reference_write [transforms=[slice(axes=[1:3])]] %1 %8
                in ()"},
        );
        let expected = Array::vector(vec![11f32, 14., 41., 11.]).unwrap();
        assert_eq!(transpose.interpret(vec![cotangent], 1), Ok(vec![expected]));

        // The windows of the grid points overlap, so each grid point stores its slices to a separate array of zeros.
        let definition = overlapping::definition(&x(10)).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let output = &transpose.definitions()[0].operation().parameters()[2];
        assert_eq!((output.r#type().rank(), output.access()), (2, KernelParameterAccess::ReadWrite));
        let cotangent = Array::vector((1..=8).map(|value| value as f32).collect::<Vec<_>>()).unwrap();
        let x = integer_matrix([1, 10], 0).reshape([10]).unwrap();
        let expected = linear_cotangent(&definition, 0, std::slice::from_ref(&x), &cotangent);
        assert_eq!(transpose.interpret(vec![x, cotangent], 2), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_transposed_tile_padding() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn padded(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(1.0);
            y.store(tiles.load([i]) * tiles.load([i + 1]));
        }

        #[kernel(crate = "crate", grid(i = 2, j = w.shape()[0]))]
        fn scaled(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [j])] w: &Array,
            #[output(data_type = F32, shape = [w.shape()[0], 3], block = [1, 2], index = [j, i], boundary = masked)]
            y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(2.0);
            y.store((tiles.load([i]) * w.load().broadcast([2], [0])).reshape([1, 2]));
        }

        // A window mask selects the padding. The pullback finds it on `x`, which the direct transpose does not take.
        let [x, w] = [vec![1f32, 2., 3.], vec![1., 10.]].map(|values| Array::vector(values).unwrap());
        let scaled = scaled::definition(&x.r#type(), &w.r#type()).unwrap();
        let verified = scaled.verify().unwrap();
        let cotangent = Array::vector(vec![1f32, 2., 3., 4., 5., 6.]).unwrap().reshape([2, 3]).unwrap();
        assert_eq!(
            verified.pullback(&[0], &[0]).unwrap().interpret(vec![x, w, cotangent], 4),
            Ok(vec![Array::vector(vec![41f32, 52., 63.]).unwrap()]),
        );

        let padded = padded::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        for (error, r#type) in [
            (verified.transpose(&[0], &[0]).unwrap_err(), "f32[3]"),
            (padded.verify().unwrap().pullback(&[0], &[0]).unwrap_err(), "f32[4]"),
        ] {
            assert_eq!(
                error,
                KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                    message: format!(
                        "kernel pushforwards and transposes support tiles of an input of type `{type}` with a padding \
                         other than zero only if the body loads them from a single window of the input, and a \
                         transpose that is not part of a pullback also requires that no two grid points share this \
                         window",
                    ),
                })),
            );
        }
    }

    #[test]
    fn test_kernel_definition_transposed_data_dependent_index() {
        #[kernel(crate = "crate", grid(i = indices.shape()[0]))]
        fn lookup(
            #[input(data_type = F32, rank = 2)] table: &Array,
            #[input(data_type = I32, rank = 1, block = [1], index = [i])] indices: &Array,
            #[output(data_type = F32, shape = [indices.shape()[0], 2], block = [1, 2], index = [i, 0])] y: &mut Array,
        ) {
            y.store(table.dynamic_index(0, indices.load().reshape([])).load().reshape([1, 2]));
        }

        // The first and the last grid point read the same row, and no grid point reads the second row. A negative index
        // counts from the end of the table, and an index outside of the table selects the nearest row.
        let matrix = |values: Vec<f32>| Array::vector(values).unwrap().reshape([3, 2]).unwrap();
        let table = matrix(vec![1., 2., 3., 4., 5., 6.]);
        let indices = Array::vector(vec![7i32, -9, -1]).unwrap();
        let definition = lookup::definition(&table.r#type(), &indices.r#type()).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let signature = "lambda %0:ref<f32[3, 2]>, %1:ref<i32[1]>, %2:ref<f32[1, 2]>, %3:ref<f32[1, 3, 2]>, \
                         %4:dimension<program_0 ∈ [0, 3)> .";
        assert_eq!(
            transpose.definitions()[0].body().to_string(),
            formatdoc! {"
                {signature}
                let %5:f32[1, 2] = reference_read %2
                    %6:i32[1] = reference_read %1
                    %7:i32[] = reshape [shape=[]] %6
                    %8:f32[2] = reshape [shape=[2]] %5
                    %9:f32[1, 2] = reshape [shape=[1, 2]] %8
                    %10:f32[3, 2] = zero [type=f32[3, 2]]
                    () = reference_write [transforms=[index(axis=0, index=0)]] %3 %10
                    %11:f32[2] = reshape [shape=[2]] %9
                    () = reference_write [transforms=[index(axis=0, index=0), index(axis=0, index=dynamic)]] %3 %11 %7
                in ()"},
        );
        assert_eq!(
            transpose.interpret(vec![table, indices, matrix(vec![1., 2., 10., 20., 100., 200.])], 3),
            Ok(vec![matrix(vec![10., 20., 0., 0., 101., 202.])]),
        );

        // The kernel stores the cotangents of single elements and of parts of rows in the same way.
        #[kernel(crate = "crate", grid(i = 1))]
        fn parts<const FORM: usize>(
            #[input(data_type = F32, rank = 2)] table: &Array,
            #[input(data_type = I32, rank = 1)] indices: &Array,
            #[output(data_type = F32, shape = [1], block = [1], index = [i])] y: &mut Array,
        ) {
            let row = indices.index(0, 0).load();
            #[specialize]
            if FORM == 0 {
                let column = indices.index(0, 1).load();
                y.store(table.dynamic_index(0, row).dynamic_index(0, column).load().reshape([1]));
            }
            #[specialize]
            if FORM == 1 {
                y.store(table.dynamic_index(0, row).slice([1..2]).load());
            }
            #[specialize]
            if FORM == 2 {
                y.store(table.index(0, 2).slice([1..2]).load());
            }
        }

        let table = matrix(vec![1., 2., 3., 4., 5., 6.]);
        let indices = Array::vector(vec![1i32, 0]).unwrap();
        let types = (table.r#type(), indices.r#type());
        for (definition, transforms, expected) in [
            (
                parts::definition::<0>(&types.0, &types.1),
                "[index(axis=0, index=dynamic), index(axis=0, index=dynamic)]",
                vec![0f32, 0., 7., 0., 0., 0.],
            ),
            (
                parts::definition::<1>(&types.0, &types.1),
                "[index(axis=0, index=dynamic), slice(axes=[1:2])]",
                vec![0., 0., 0., 7., 0., 0.],
            ),
            (
                parts::definition::<2>(&types.0, &types.1),
                "[slice(axes=[2:3, 0:2]), index(axis=0, index=0), slice(axes=[1:2])]",
                vec![0., 0., 0., 0., 0., 7.],
            ),
        ] {
            let transpose = definition.unwrap().verify().unwrap().pullback(&[0], &[0]).unwrap();
            let body = transpose.definitions()[0].body().to_string();
            assert!(body.contains(&format!("() = reference_write [transforms={transforms}] %3")));
            let inputs = vec![table.clone(), indices.clone(), Array::vector(vec![7f32]).unwrap()];
            assert_eq!(transpose.interpret(inputs, 1), Ok(vec![matrix(expected)]));
        }

        // The index removes the last axis of the slice `[0:1, 0:3, 1:2]`. Its first axis also has extent 1 but remains.
        #[kernel(crate = "crate", grid(i = 1))]
        fn column(
            #[input(data_type = F32, rank = 3)] x: &Array,
            #[output(data_type = F32, shape = [1], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.index(2, 1).slice([0..1, 1..2]).load().reshape([1]));
        }

        let x = table.reshape([1, 3, 2]).unwrap();
        let definition = column::definition(&x.r#type()).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let body = transpose.definitions()[0].body().to_string();
        let transforms = "[slice(axes=[0:1, 0:3, 1:2]), index(axis=2, index=0), slice(axes=[0:1, 1:2])]";
        assert!(body.contains(transforms));
        let expected = matrix(vec![0., 0., 0., 7., 0., 0.]).reshape([1, 3, 2]).unwrap();
        assert_eq!(transpose.interpret(vec![x, Array::vector(vec![7f32]).unwrap()], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_definition_transposed_incomplete_inputs() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn prefix(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [2], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.load() * 3.0);
        }

        // No grid point reads the last element of `x`.
        let definition = prefix::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let inputs = [vec![1f32, 1., 1.], vec![1., 10.]].map(|values| Array::vector(values).unwrap());
        assert_eq!(transpose.interpret(inputs.to_vec(), 2), Ok(vec![Array::vector(vec![3f32, 30., 0.]).unwrap()]));
        assert_eq!(
            transpose.definitions()[0].verify().unwrap().pullback(&[0], &[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation does not support read-write parameters".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_definition_transposed_verification_limit() {
        // Verification cannot enumerate this grid to find out which elements it covers, but it can prove that no two
        // grid points share one of them.
        #[kernel(crate = "crate", grid(i = x.shape()[0] - 1))]
        fn shifted(
            #[input(data_type = F32, rank = 1, block = [1], start = [i + 1])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0] - 1], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.load());
        }

        let definition = shifted::definition(&ArrayType::new_static(DataType::F32, [6])).unwrap();
        let transpose = definition.verify_with_limit(4).unwrap().pullback(&[0], &[0]).unwrap();
        let access = transpose.definitions()[0].operation().parameters()[2].access();
        assert_eq!(access, KernelParameterAccess::ReadWrite);
        assert_eq!(
            transpose.interpret(
                vec![Array::vector(vec![0f32; 6]).unwrap(), Array::vector(vec![1f32, 2.0, 3.0, 4.0, 5.0]).unwrap()],
                5,
            ),
            Ok(vec![Array::vector(vec![0f32, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap()]),
        );

        // Only an enumeration can prove that no two grid points load the same tile.
        #[kernel(crate = "crate", grid(i = x.shape()[0]))]
        fn reversed(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([1]);
            y.store(tiles.load([x.shape()[0] - 1 - i]));
        }

        let definition = reversed::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap();
        let verified = definition.verify_with_limit(4).unwrap();
        for error in [verified.transpose(&[0], &[0]).unwrap_err(), verified.pullback(&[0], &[0]).unwrap_err()] {
            assert_eq!(
                error,
                KernelTransformError::Unsupported {
                    message: "a kernel cannot be transposed with respect to input 0 of type `f32[5]` because \
                              verification must compare the windows of its cotangent at all 5 grid points, which \
                              exceeds the limit of 4 that `KernelDefinition::verify_with_limit` can raise"
                        .to_owned(),
                },
            );
        }

        let transpose = definition.verify_with_limit(5).unwrap().transpose(&[0], &[0]).unwrap();
        assert_eq!(
            transpose.interpret(vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0, 5.0]).unwrap()], 5),
            Ok(vec![Array::vector(vec![5f32, 4.0, 3.0, 2.0, 1.0]).unwrap()]),
        );
    }

    #[test]
    fn test_accumulation_new() {
        let accumulation = |shared_axes: &[usize], can_carry, maximum_size| {
            Accumulation::new(shared_axes, can_carry, &[2, 5, 5, 3], 10, maximum_size)
                .map(|accumulation| (accumulation.leading_axes, accumulation.carry_axis))
        };
        assert_eq!(accumulation(&[], true, 10), Ok((vec![], None)));
        assert_eq!(accumulation(&[0, 1], true, 100), Ok((vec![0, 1], None)));
        assert_eq!(accumulation(&[0, 1], true, 99), Ok((vec![0], Some(1))));
        assert_eq!(accumulation(&[0, 1, 2, 3], true, 300), Ok((vec![0, 2, 3], Some(1))));
        assert!(accumulation(&[0, 1, 2, 3], true, 299).is_err());
        assert_eq!(
            accumulation(&[0, 1], false, 99),
            Err("the grid points along the axes [0, 1] with extents [2, 5] may share elements of it, and a separate \
                 cotangent of 10 bytes for each of them would exceed the 99 bytes of all arrays of the transpose, \
                 so load the parts of an overlapping window as separate tiles to avoid this"
                .to_owned()),
        );

        // The size of the partial cotangents overflows.
        let accumulation = Accumulation::new(&[0, 1], true, &[usize::MAX, 2], 4, usize::MAX).unwrap();
        assert_eq!((accumulation.leading_axes, accumulation.carry_axis), (vec![1], Some(0)));
    }
}
