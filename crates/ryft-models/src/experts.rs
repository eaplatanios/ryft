//! Project activations through the stacked weight matrices of routed experts.
//!
//! In a mixture of experts, these matrices account for most of the parameters. Their precision affects both memory use
//! and speed. The model uses the [`ExpertProjector`] trait to specify which activations each expert receives. In
//! Inkling 2, all experts read the same input for the first projection. Each expert then feeds its own activations to
//! the second projection.
//!
//! Choose the projector to match the weights you have and whether you need gradients.
//!
//!   - [`FloatingExpertProjector`] computes both projections at one floating-point data type with ordinary gradients.
//!   - [`BlockScaledExpertProjector`] quantizes floating-point weights on every call and implements the mixed precision
//!     training recipe of Inkling 2.
//!   - [`QuantizedExpertProjector`] reuses the quantized weights and scales from a checkpoint for inference.
//!
//! For full sequences and batched decoding, Inkling 2 projects all experts and zeros the contributions of unselected
//! experts. When decoding one token, the model passes the selected indices so each projector can gather just the
//! weights it needs. Other implementations can read the selected matrices directly from the stack.

use std::cell::RefCell;

use ryft_core::{
    Abs, Add, ArrayMemberType, ArrayOperations, ArrayType, BlockQuantize, BlockQuantizedValue, BlockScaleFormat,
    BlockScaleRule, BlockScaledDot, BlockScaledDotConfiguration, BlockScaledDotResidualPolicy, BlockScaledDotResiduals,
    Broadcast, Clamp, Compare, CompositeCallContext, CompositeVjp, ConvertElementType, CustomRuleDefinition, DataType,
    Div, Domain, DomainTracer, DomainTracingContext, Dot, DotDimensionNumbers, Fill, Floor, Gather, GatherMode, Iota,
    ManualVariationAlignment, Mul, ProgramError, Random, Reduce, ReductionKind, Rem, Reshape, ScaledDot,
    ScaledDotOperation, Select, StagingContext, Sub, SymbolicZeroVjp, Transpose, Typed, Value, block_scaled_dot,
};

use crate::layers::static_shape;

// TODO(eaplatanios): Review this module.

/// Scaling a row maximum to `6 · 256` leaves room for a block scale of `384` when the four-over-six rule chooses the
/// smaller element magnitude `4`.
const NVFP4_ACTIVATION_DENOMINATOR: f64 = 6.0 * 256.0;

/// Contraction of activations with the stacked projection matrices of routed experts. Implementations choose the
/// numerical precision of the contraction and of its gradients. Refer to the [module documentation](self) for the
/// provided implementations.
pub trait ExpertProjector<V> {
    /// Contracts one input per token with every expert, computing `y[m, e, o] = ∑ₖ x[m, k] · w[e, o, k]`.
    ///
    /// # Parameters
    ///
    ///   - `layer`: Index of the physical layer that owns `weights`, which implementations may use to select a
    ///     format.
    ///   - `input`: Activations of shape `[tokens, inputs]`.
    ///   - `weights`: Stacked projections of shape `[experts, outputs, inputs]`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the shapes do not match or if the implementation cannot contract them.
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError>;

    /// Contracts one input per token and expert with that expert, computing
    /// `y[m, e, o] = ∑ₖ x[m, e, k] · w[e, o, k]`.
    ///
    /// # Parameters
    ///
    ///   - `layer`: Index of the physical layer that owns `weights`, which implementations may use to select a
    ///     format.
    ///   - `input`: Activations of shape `[tokens, experts, inputs]`.
    ///   - `weights`: Stacked projections of shape `[experts, outputs, inputs]`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the shapes do not match or if the implementation cannot contract them.
    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError>;

    /// Contracts one token with its selected experts, returning `[1, selected, outputs]` in the order of `indices`.
    /// Indices outside the stack are [clipped](GatherMode::Clip) to the nearest expert. The default implementation
    /// gathers the selected matrices and calls [`Self::project_shared`]. Other implementations can index the full
    /// stack during the contraction.
    ///
    /// # Parameters
    ///
    ///   - `layer`: Index of the physical layer that owns `weights`.
    ///   - `input`: Shared activations of shape `[1, inputs]`.
    ///   - `weights`: Full stack of projections of shape `[experts, outputs, inputs]`.
    ///   - `indices`: Selected expert indices of shape `[selected]` and type `i32`, in strictly increasing order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if selecting the experts or contracting their projections fails.
    fn project_selected_shared(&self, layer: usize, input: &V, weights: &V, indices: &V) -> Result<V, ProgramError>
    where
        V: Typed<Type: ArrayMemberType> + Gather + Reshape,
    {
        self.project_shared(layer, input, &weights.gather_axis(indices, 0, GatherMode::Clip)?)
    }

    /// Contracts the activations of each selected expert with its own projection for one token. The result has
    /// shape `[1, selected, outputs]` in the order of `indices`. Indices outside the stack are
    /// [clipped](GatherMode::Clip) to the nearest expert. The default implementation gathers the selected matrices
    /// and calls [`Self::project_grouped`]. Other implementations can index the full stack during the contraction.
    ///
    /// # Parameters
    ///
    ///   - `layer`: Index of the physical layer that owns `weights`.
    ///   - `input`: Activations of shape `[1, selected, inputs]` in the order of `indices`.
    ///   - `weights`: Full stack of projections of shape `[experts, outputs, inputs]`.
    ///   - `indices`: Selected expert indices of shape `[selected]` and type `i32`, in strictly increasing order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if selecting the experts or contracting their projections fails.
    fn project_selected_grouped(&self, layer: usize, input: &V, weights: &V, indices: &V) -> Result<V, ProgramError>
    where
        V: Typed<Type: ArrayMemberType> + Gather + Reshape,
    {
        self.project_grouped(layer, input, &weights.gather_axis(indices, 0, GatherMode::Clip)?)
    }

    /// Contracts activations with a stack of quantized weights. The result has shape `[tokens, selected, outputs]` in
    /// the order of `indices`, or `[tokens, experts, outputs]` when `indices` is absent.
    ///
    /// # Parameters
    ///
    ///   - `layer`: Index of the physical layer that owns the projection.
    ///   - `input`: Shared activations `[tokens, inputs]` or grouped activations `[tokens, selected, inputs]`, with one
    ///     group per expert when `indices` is absent.
    ///   - `elements`: Packed `NVFP4` bytes of type `U8` and shape `[experts, outputs, inputs / 2]`, low nibble first,
    ///     or `MXFP8` elements of type `F8E4M3FN` and shape `[experts, outputs, inputs]`.
    ///   - `scales`: One scale per block along the input axis. Each `NVFP4` scale has type `F8E4M3FN` and covers 16
    ///     inputs. Each `MXFP8` scale has type `F8E8M0FNU` and covers 32 inputs.
    ///   - `global_scale`: Per-expert `f32` scales of shape `[experts, 1, 1]` for `NVFP4`, or `None` for `MXFP8`.
    ///   - `indices`: Optional `i32` vector of expert indices. Out-of-range indices are clipped to the nearest expert.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs or if the projector only accepts floating-point weights.
    fn project_quantized(
        &self,
        layer: usize,
        input: &V,
        elements: &V,
        scales: &V,
        global_scale: Option<&V>,
        indices: Option<&V>,
    ) -> Result<V, ProgramError> {
        let _ = (input, elements, scales, global_scale, indices);
        Err(ProgramError::InvalidArgument {
            message: format!("projector does not support quantized weights in layer {layer}"),
        })
    }
}

/// [`ExpertProjector`] that converts activations and weights to one floating-point data type and contracts them at
/// that data type, which is also the data type of its results.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FloatingExpertProjector {
    /// Data type at which the contractions are computed.
    compute_type: DataType,
}

impl FloatingExpertProjector {
    /// Creates a new [`FloatingExpertProjector`] that contracts at `compute_type`.
    #[inline]
    pub fn new(compute_type: DataType) -> Self {
        Self { compute_type }
    }

    /// Returns the data type at which the contractions are computed.
    #[inline]
    pub fn compute_type(&self) -> DataType {
        self.compute_type
    }
}

impl<V: ArrayOperations> ExpertProjector<V> for FloatingExpertProjector {
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let _ = layer;
        input.convert_element_type(self.compute_type)?.dot(
            &weights.convert_element_type(self.compute_type)?,
            &DotDimensionNumbers::new(vec![1], vec![2], Vec::new(), Vec::new()),
        )
    }

    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        // The contraction places its batch dimension (i.e., the experts) first, so tokens and experts are swapped
        // back afterwards.
        let _ = layer;
        input
            .convert_element_type(self.compute_type)?
            .dot(
                &weights.convert_element_type(self.compute_type)?,
                &DotDimensionNumbers::new(vec![2], vec![2], vec![1], vec![0]),
            )?
            .transpose([1, 0, 2])
    }
}

/// Block-scaled format of an expert projection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BlockScaledFormat {
    /// `NVFP4` for both inputs of the forward contraction. Weights are quantized per expert, with the block scale that
    /// maps the largest magnitude of a block to the largest element magnitude, and activations per token, with the
    /// four-over-six rule.
    Nvfp4,

    /// `MXFP8` for both inputs of the forward contraction, with block scales that are rounded up to a power of two.
    Mxfp8,
}

impl BlockScaledFormat {
    /// Returns the activation quantizer shared by training and inference.
    fn activation_format(self) -> BlockScaleFormat {
        match self {
            Self::Nvfp4 => BlockScaleFormat::nvfp4().with_scale_rule(BlockScaleRule::FourOverSix),
            Self::Mxfp8 => BlockScaleFormat::mxfp8().with_scale_rule(BlockScaleRule::RoundUp),
        }
    }

    /// Returns the [`BlockScaledDotConfiguration`] of the mixed precision training recipe for projections in this
    /// format that contract with `dimensions`. Refer to [`BlockScaledExpertProjector`] for the recipe.
    fn configuration(self, dimensions: DotDimensionNumbers) -> BlockScaledDotConfiguration {
        let mxfp8 = Self::Mxfp8.activation_format();
        let configuration = match self {
            Self::Nvfp4 => BlockScaledDotConfiguration::new(dimensions, BlockScaleFormat::nvfp4())
                .with_lhs_format(self.activation_format()),
            Self::Mxfp8 => BlockScaledDotConfiguration::new(dimensions, mxfp8),
        };
        configuration
            .with_gradient_format(mxfp8)
            .with_quantized_backward(true)
            .with_residual_policy(BlockScaledDotResidualPolicy::Quantized)
            .with_stochastic_gradient_rounding(true)
    }
}

/// Tracers of the inputs of a block-scaled projection, namely the activations, the weights, and the optional global
/// scales and random generator state of [`BlockScaledDot::call`].
type ProjectionInputs<D> = (DomainTracer<D>, DomainTracer<D>, [Vec<DomainTracer<D>>; 4]);

/// Retained block-scaled projection functions for a backend [`Domain`] `D`, one for every combination of
/// [`BlockScaledFormat`] and input layout. The functions own their differentiation rules, so they are created once
/// (e.g., before a training step is compiled) and shared by every [`BlockScaledExpertProjector`] of that domain.
pub struct BlockScaledProjections<D: Domain<Type = ArrayType>>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Projections of shared inputs, for `NVFP4` and for `MXFP8`.
    shared: [BlockScaledDot<D>; 2],

    /// Projections of grouped inputs, for `NVFP4` and for `MXFP8`.
    grouped: [BlockScaledDot<D>; 2],
}

impl<D: Domain<Type = ArrayType>> BlockScaledProjections<D>
where
    D::Constant: 'static,
    D::Operation: 'static + From<ScaledDotOperation>,
    DomainTracer<D>: Abs
        + Add
        + Broadcast
        + BlockQuantize
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Dot
        + Floor
        + Mul
        + ManualVariationAlignment<ArrayType>
        + Random
        + Reduce
        + Rem
        + Reshape
        + Select
        + Sub
        + Transpose,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>
        + Fill<f64, DomainTracer<D>>
        + Iota<DomainTracer<D>>,
{
    /// Creates the block-scaled projection functions of domain `D`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a projection function cannot be created.
    pub fn new() -> Result<Self, ProgramError> {
        // Shared inputs `[tokens, inputs]` contract with `[experts, outputs, inputs]` into
        // `[tokens, experts, outputs]`. Grouped inputs `[tokens, experts, inputs]` pair their experts with those of
        // the weights as a batching dimension, which the contraction places first.
        let shared = || DotDimensionNumbers::new(vec![1], vec![2], Vec::new(), Vec::new());
        let grouped = || DotDimensionNumbers::new(vec![2], vec![2], vec![1], vec![0]);
        Ok(Self {
            shared: [
                block_scaled_dot(BlockScaledFormat::Nvfp4.configuration(shared()))?,
                block_scaled_dot(BlockScaledFormat::Mxfp8.configuration(shared()))?,
            ],
            grouped: [
                block_scaled_dot(BlockScaledFormat::Nvfp4.configuration(grouped()))?,
                block_scaled_dot(BlockScaledFormat::Mxfp8.configuration(grouped()))?,
            ],
        })
    }
}

/// [`ExpertProjector`] that contracts block-scaled values and implements the mixed precision training recipe of the
/// Inkling 2 models, which is described in the Thinking Machines article ["End-to-End 4-Bit
/// Training"](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/). Every projection is a [`block_scaled_dot`]
/// of `ryft-core`, so the quantizers, the contractions of narrow values, and the backward rule are those of
/// [`BlockQuantize`], [`ScaledDot`], and [`BlockScaledDot`]. Backends can lower eligible contractions to native
/// block-scaled matrix products.
///
/// # Forward
///
/// Layers before the provided number of `NVFP4` layers use [`BlockScaledFormat::Nvfp4`] and the remaining layers use
/// [`BlockScaledFormat::Mxfp8`]. Both inputs of a projection are quantized along the contracted dimension, the weights
/// from their floating-point master values on every call and the activations from the values that the model computed,
/// and the projection is the contraction of the quantized inputs, `y = x_q · w_qᵀ`, accumulated in `f32`.
///
/// `NVFP4` weights have one global scale per expert, `amax / 2688` for the largest magnitude `amax` of the expert, and
/// block scales that map the largest magnitude of every block to the largest element. `NVFP4` activations have one
/// global scale per row, `amax / 1536`, and block scales that follow the four-over-six rule. `MXFP8` block scales are
/// rounded up to a power of two. These are the rules of the weights of the Inkling 2 Mini release and of its native
/// reference kernels, which the host codecs of [`ryft_checkpoints::codecs`] reproduce byte for byte. The quantizers
/// here compute the same rules with the arithmetic of `ryft-core`, which divides where the reference kernels multiply
/// by reciprocals, so individual values can round differently.
///
/// # Backward
///
/// The backward pass only uses the quantized forward inputs, which are the residuals that the forward pass keeps in
/// their narrow formats (see [`BlockScaledDotResidualPolicy::Quantized`]). For an output cotangent `g`, the gradients
/// are `dx = g · w_q` and `dw = gᵀ · x_q`. Each of the two contractions runs over a different dimension than the
/// forward contraction, so its inputs are regrouped along that dimension (i.e., along the outputs for `dx` and along
/// the tokens for `dw`) and quantized again to `MXFP8` with stochastic rounding, as is the cotangent. Stochastic
/// rounding makes every such input equal to the quantized forward input in expectation. The gradients pass straight
/// through the forward quantizers to the unquantized inputs, and the scales of the forward quantizers are treated as
/// constants.
///
/// Quantizing along the tokens needs a number of tokens that is a multiple of 32, and quantizing along the outputs
/// needs a number of outputs that is a multiple of 32.
///
/// # Stochastic Rounding
///
/// A projector is created with one random generator state and derives an independent state for every projection
/// that it computes, in the order of the calls. A model that calls its projector in a fixed order therefore draws
/// reproducible noise that differs between layers, between the applications of a shared layer, and between the two
/// projections of a layer. A projector must be created with a fresh state for every training step.
pub struct BlockScaledExpertProjector<'o, D: Domain<Type = ArrayType>, V>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Retained projection functions.
    projections: &'o BlockScaledProjections<D>,

    /// Number of leading layers whose projections use `NVFP4`.
    nvfp4_layer_count: usize,

    /// Data type of the results of the projections.
    output_type: DataType,

    /// Random generator state from which the state of the next projection is derived.
    random_state: RefCell<V>,
}

impl<'o, D: Domain<Type = ArrayType>, V> BlockScaledExpertProjector<'o, D, V>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Creates a new [`BlockScaledExpertProjector`].
    ///
    /// # Parameters
    ///
    ///   - `projections`: Retained projection functions of the domain of the values that are projected.
    ///   - `nvfp4_layer_count`: Number of leading layers whose projections use `NVFP4`.
    ///   - `output_type`: Data type that the results of the projections are converted to.
    ///   - `random_state`: Random generator state (refer to [`Random`]) that seeds stochastic rounding.
    #[inline]
    pub fn new(
        projections: &'o BlockScaledProjections<D>,
        nvfp4_layer_count: usize,
        output_type: DataType,
        random_state: V,
    ) -> Self {
        Self { projections, nvfp4_layer_count, output_type, random_state: RefCell::new(random_state) }
    }

    /// Returns the [`BlockScaledFormat`] of the projections of `layer`.
    #[inline]
    pub fn format(&self, layer: usize) -> BlockScaledFormat {
        if layer < self.nvfp4_layer_count { BlockScaledFormat::Nvfp4 } else { BlockScaledFormat::Mxfp8 }
    }
}

impl<D, V, C> ExpertProjector<V> for BlockScaledExpertProjector<'_, D, V>
where
    D: Domain<Type = ArrayType>,
    D::Constant: 'static,
    D::Operation: 'static,
    DomainTracer<D>: 'static,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
    V: ArrayOperations<Type = ArrayType> + Value<Domain = C> + ManualVariationAlignment<ArrayType> + Random,
    C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
    CustomRuleDefinition<C::Constant, C::Operation>: CompositeVjp<
            SymbolicZeroVjp<
                D::Constant,
                D::Operation,
                ProjectionInputs<D>,
                DomainTracer<D>,
                BlockScaledDotResiduals<DomainTracer<D>>,
            >,
            DomainTracer<D>,
            ProjectionInputs<D>,
            DomainTracer<D>,
        >,
{
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let projection = &self.projections.shared[self.format(layer) as usize];
        self.project(projection, layer, input, weights)
    }

    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        // The contraction places its batching dimension (i.e., the experts) first, so tokens and experts are swapped
        // back afterwards.
        let projection = &self.projections.grouped[self.format(layer) as usize];
        self.project(projection, layer, input, weights)?.transpose([1, 0, 2])
    }
}

impl<D, V, C> BlockScaledExpertProjector<'_, D, V>
where
    D: Domain<Type = ArrayType>,
    D::Constant: 'static,
    D::Operation: 'static,
    DomainTracer<D>: 'static,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
    V: ArrayOperations<Type = ArrayType> + Value<Domain = C> + ManualVariationAlignment<ArrayType> + Random,
    C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
    CustomRuleDefinition<C::Constant, C::Operation>: CompositeVjp<
            SymbolicZeroVjp<
                D::Constant,
                D::Operation,
                ProjectionInputs<D>,
                DomainTracer<D>,
                BlockScaledDotResiduals<DomainTracer<D>>,
            >,
            DomainTracer<D>,
            ProjectionInputs<D>,
            DomainTracer<D>,
        >,
{
    /// Calls `projection` for `layer` with the global scales of its format and a random generator state that is
    /// derived from the state of this projector. The result has the layout of the contraction and the output data
    /// type of this projector.
    fn project(&self, projection: &BlockScaledDot<D>, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let (random_state, mut call_states) = self.random_state.borrow().split_rng_key(1)?;
        *self.random_state.borrow_mut() = random_state;
        let input = input.convert_element_type(DataType::F32)?;
        let weights = weights.convert_element_type(DataType::F32)?;

        // `NVFP4` activations have one global scale per row (i.e., per token, and per expert for grouped inputs), and
        // `NVFP4` weights have one per expert. `MXFP8` has no global scales.
        let (input_scales, weights_scales) = match self.format(layer) {
            BlockScaledFormat::Nvfp4 => {
                let input_rank = static_shape(&input)?.len();
                (
                    Some(global_scales(&input, &[input_rank - 1], NVFP4_ACTIVATION_DENOMINATOR)?),
                    Some(global_scales(&weights, &[1, 2], 2688.0)?),
                )
            }
            BlockScaledFormat::Mxfp8 => (None, None),
        };
        projection
            .call(input, weights, input_scales, weights_scales, None, Some(call_states.remove(0)))?
            .convert_element_type(self.output_type)
    }
}

/// Projects activations against fixed `NVFP4` or `MXFP8` weights during inference. Use
/// [`ExpertProjector::project_quantized`] to pass the weights with their scales. Selecting experts gathers the
/// corresponding scales and element bytes together, before any `NVFP4` bytes are split into pairs of elements.
///
/// Only the activations are quantized, using the same rules as [`BlockScaledExpertProjector`]. [`ScaledDot`] contracts
/// them with the original weight codes and block scales, accumulates in `f32` and applies the global scales. The
/// backend determines whether the contraction uses a native block-scaled matrix product. For gradients, train with
/// floating-point master weights and [`BlockScaledExpertProjector`] instead.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuantizedExpertProjector {
    /// Data type of the projection after scaling.
    output_type: DataType,
}

impl QuantizedExpertProjector {
    /// Creates a projector that converts each result to `output_type` after applying the scales.
    #[inline]
    pub fn new(output_type: DataType) -> Self {
        Self { output_type }
    }
}

impl<V: ArrayOperations + BlockQuantize> ExpertProjector<V> for QuantizedExpertProjector
where
    V::Type: ArrayMemberType,
    BlockQuantizedValue<V>: ScaledDot<V::Type, V>,
{
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let _ = (input, weights);
        Err(ProgramError::InvalidArgument {
            message: format!("expected quantized weights for the shared projection in layer {layer}"),
        })
    }

    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let _ = (input, weights);
        Err(ProgramError::InvalidArgument {
            message: format!("expected quantized weights for the grouped projection in layer {layer}"),
        })
    }

    fn project_quantized(
        &self,
        layer: usize,
        input: &V,
        elements: &V,
        scales: &V,
        global_scale: Option<&V>,
        indices: Option<&V>,
    ) -> Result<V, ProgramError> {
        let input_shape = static_shape(input)?;
        let (&[tokens, inputs] | &[tokens, _, inputs]) = input_shape.as_slice() else {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected rank-2 or rank-3 expert activations in layer {layer}"),
            });
        };
        let &[experts, outputs, width] = static_shape(elements)?.as_slice() else {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected rank-3 expert weights in layer {layer}"),
            });
        };
        let (format, per_byte) = match (elements.r#type().as_array_type()?.data_type(), global_scale) {
            (DataType::U8, Some(scale))
                if scale.r#type().as_array_type()?.data_type() == DataType::F32
                    && static_shape(scale)? == [experts, 1, 1] =>
            {
                (BlockScaledFormat::Nvfp4.activation_format(), 2)
            }
            (DataType::F8E4M3FN, None) => (BlockScaledFormat::Mxfp8.activation_format(), 1),
            _ => {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "expected `NVFP4` weights with per-expert scales or `MXFP8` weights in layer {layer}"
                    ),
                });
            }
        };
        let selected = if let Some(indices) = indices {
            let shape = static_shape(indices)?;
            if shape.len() != 1 || indices.r#type().as_array_type()?.data_type() != DataType::I32 {
                return Err(ProgramError::InvalidArgument {
                    message: "expected an `i32` vector of expert indices".to_string(),
                });
            }
            shape[0]
        } else {
            experts
        };
        let blocks = inputs / format.block_size();
        if !inputs.is_multiple_of(format.block_size())
            || width != inputs / per_byte
            || scales.r#type().as_array_type()?.data_type() != format.scale_type()
            || static_shape(scales)? != [experts, outputs, blocks]
        {
            return Err(ProgramError::InvalidArgument {
                message: format!("incompatible expert weights or block scales for {inputs} inputs in layer {layer}"),
            });
        }

        // Gather before unpacking so a single token only expands the bytes of its selected experts.
        let select = |value: &V| match indices {
            Some(indices) => value.gather_axis(indices, 0, GatherMode::Clip),
            None => Ok(value.clone()),
        };
        let elements = select(elements)?;
        let scales = select(scales)?;
        let global_scale = global_scale.map(select).transpose()?;
        let elements = if per_byte == 2 {
            elements.bitcast_element_type(format.element_type())?.reshape([selected, outputs, inputs])?
        } else {
            elements
        };

        let input = input.convert_element_type(DataType::F32)?;
        let input_scale = if format.has_global_scale() {
            Some(global_scales(&input, &[input_shape.len() - 1], NVFP4_ACTIVATION_DENOMINATOR)?)
        } else {
            None
        };
        let input = input.block_quantize_with_options(
            format.block_size(),
            format.element_type(),
            format.scale_type(),
            format.scale_rule(),
            -1,
            input_scale.as_ref(),
            None,
        )?;

        let output = if input_shape.len() == 2 {
            // Stacking the experts' rows makes this a single matrix product without replicating the shared input. Each
            // expert's global scale follows all its rows into the flattened output axis.
            let rows = selected * outputs;
            let mut weights =
                BlockQuantizedValue::new(elements.reshape([rows, inputs])?, scales.reshape([rows, blocks])?);
            if let Some(scale) = global_scale {
                weights.global_scale = Some(scale.broadcast_to([selected, outputs, 1])?.reshape([rows, 1])?);
            }
            let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
            input.scaled_dot(&weights, Some(&dimensions), None)?.reshape([tokens, selected, outputs])?
        } else {
            // The expert axis is the batch dimension, which the contraction places before the token axis.
            let weights = BlockQuantizedValue { elements, scales, global_scale };
            let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![1], vec![0]);
            input.scaled_dot(&weights, Some(&dimensions), None)?.transpose([1, 0, 2])?
        };
        output.convert_element_type(self.output_type)
    }
}

/// Returns the grouped `NVFP4` global scales of `values`, which have the extent one along `axes` and hold, for every
/// group of values that share their indices along the other axes, the largest magnitude of the group divided by
/// `denominator`. A group of zeros gets the smallest positive normal scale rather than zero, so that its values divide
/// to zero.
fn global_scales<V: ArrayOperations>(values: &V, axes: &[usize], denominator: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let mut shape = static_shape(values)?;
    axes.iter().for_each(|&axis| shape[axis] = 1);
    let amax = values.abs()?.reduce(axes, ReductionKind::Max)?.reshape(shape)?;
    Div::div(&amax, &amax.fill_like(denominator)?)?.max(&amax.fill_like(f32::MIN_POSITIVE)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_checkpoints::codecs::{
        Nvfp4OuterScale, Nvfp4ScaleSelection, decode_mxfp8, decode_nvfp4, encode_mxfp8, encode_nvfp4,
    };
    use ryft_core::{Array, ArrayOperation, EagerContext, RandomAlgorithm, Slice, differentiate_at};

    use super::*;

    /// Domain of the eager reference backend.
    type TestDomain = EagerContext<Array, ArrayOperation<Array>>;

    /// Returns an `f32` array of the provided shape with reproducible pseudo-random values in `[-1, 1)`.
    fn random_array(shape: &[usize], seed: u64) -> Array {
        let mut state = seed;
        let values = (0..shape.iter().product::<usize>())
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                2.0 * ((state >> 40) as f32 / (1u32 << 24) as f32) - 1.0
            })
            .collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::F32, shape.to_vec()), &values).unwrap()
    }

    /// Returns a random generator state for `seed`.
    fn random_state(seed: u64) -> Array {
        Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[seed, 0u64]).unwrap()
    }

    /// Returns the values that the host codecs give for the forward quantization of `values` in `format`, with one
    /// outer scale per `group_size` values for `NVFP4` weights and one per trailing axis row for `NVFP4` activations.
    fn host_quantized(
        format: BlockScaledFormat,
        values: &Array,
        row_size: usize,
        weights_group_size: Option<usize>,
    ) -> Vec<f32> {
        let values = values.elements::<f32>().unwrap();
        match (format, weights_group_size) {
            (BlockScaledFormat::Mxfp8, _) => {
                let (elements, exponents) = encode_mxfp8(&values).unwrap();
                decode_mxfp8(&elements, &exponents).unwrap()
            }
            (BlockScaledFormat::Nvfp4, Some(group_size)) => values
                .chunks_exact(group_size)
                .flat_map(|group| {
                    let amax = group.iter().fold(0.0f32, |amax, value| amax.max(f32::abs(*value)));
                    let outer_scale = Nvfp4OuterScale::for_weights(amax, 2688.0).unwrap();
                    let (packed, scales) = encode_nvfp4(group, outer_scale, Nvfp4ScaleSelection::Six).unwrap();
                    decode_nvfp4(&packed, &scales, outer_scale.scale()).unwrap()
                })
                .collect(),
            (BlockScaledFormat::Nvfp4, None) => values
                .chunks_exact(row_size)
                .flat_map(|row| {
                    let outer_scale = Nvfp4OuterScale::for_activations(row);
                    let (packed, scales) = encode_nvfp4(row, outer_scale, Nvfp4ScaleSelection::FourOverSix).unwrap();
                    decode_nvfp4(&packed, &scales, outer_scale.scale()).unwrap()
                })
                .collect(),
        }
    }

    /// Asserts that two lists of `f32` values agree within a relative `tolerance` of the largest expected magnitude.
    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        let magnitude = expected.iter().fold(0.0f32, |magnitude, value| magnitude.max(f32::abs(*value)));
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance * magnitude,
                "element {index}: {actual} is not close to {expected}",
            );
        }
    }

    /// Returns projections with distinct first and last experts and a large, unselected middle expert.
    fn projection_weights() -> Array {
        Array::from_elements(ArrayType::new_static(DataType::F32, [3, 1, 2]), &[1.0f32, 2.0, 90.0, 90.0, 2.0, -3.0])
            .unwrap()
    }

    #[test]
    fn test_expert_projector_project_selected_shared() {
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input = Array::matrix(1, 2, vec![1.0f32, 2.0]).unwrap();
        let weights = projection_weights();
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        let expected = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 1]), &[5.0f32, -4.0]).unwrap();
        assert_eq!(projector.project_selected_shared(0, &input, &weights, &indices).unwrap(), expected);
        let clipped = Array::vector(vec![-1i32, 3]).unwrap();
        assert_eq!(projector.project_selected_shared(0, &input, &weights, &clipped).unwrap(), expected);
    }

    #[test]
    fn test_expert_projector_project_selected_grouped() {
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input =
            Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 2]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let weights = projection_weights();
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        let expected = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 1]), &[5.0f32, -6.0]).unwrap();
        assert_eq!(projector.project_selected_grouped(0, &input, &weights, &indices).unwrap(), expected);
        let clipped = Array::vector(vec![-1i32, 3]).unwrap();
        assert_eq!(projector.project_selected_grouped(0, &input, &weights, &clipped).unwrap(), expected);
    }

    #[test]
    fn test_expert_projector_project_selected_differentiation() {
        // The gradient of each projection reaches the selected rows of the original stack.
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input = Array::matrix(1, 2, vec![1.0f32, 2.0]).unwrap();
        let shared = projection_weights();
        let grouped =
            Array::from_elements(ArrayType::new_static(DataType::F32, [3, 1, 1]), &[2.0f32, 90.0, -1.0]).unwrap();
        let (input, shared, grouped) = differentiate_at((input, shared, grouped))
            .with_captures(Array::vector(vec![0i32, 2]).unwrap())
            .gradient(|(input, shared, grouped), indices| {
                let output = projector.project_selected_shared(0, &input, &shared, &indices)?;
                projector
                    .project_selected_grouped(0, &output, &grouped, &indices)?
                    .reduce(&[0, 1, 2], ReductionKind::Sum)
            })
            .unwrap();
        assert_eq!(input.elements::<f32>().unwrap(), vec![0.0, 7.0]);
        assert_eq!(shared.elements::<f32>().unwrap(), vec![2.0, 4.0, 0.0, 0.0, -1.0, -2.0]);
        assert_eq!(grouped.elements::<f32>().unwrap(), vec![5.0, 0.0, -4.0]);
    }

    #[test]
    fn test_expert_projector_project_quantized() {
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input = Array::matrix(1, 32, vec![1.0f32; 32]).unwrap();
        let weights = Array::new(ArrayType::new_static(DataType::F8E4M3FN, [1, 1, 32]), vec![0x38; 32]).unwrap();
        let scales = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [1, 1, 1]), vec![127]).unwrap();
        assert!(matches!(
            projector.project_quantized(2, &input, &weights, &scales, None, None),
            Err(ProgramError::InvalidArgument { message })
                if message == "projector does not support quantized weights in layer 2"
        ));
    }

    #[test]
    fn test_floating_expert_projector_new() {
        assert_eq!(FloatingExpertProjector::new(DataType::BF16).compute_type(), DataType::BF16);
    }

    #[test]
    fn test_floating_expert_projector_project_shared() {
        // Two tokens, two experts with two outputs each, and three inputs.
        let input = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0]).unwrap();
        let weights = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 2, 3]),
            &[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0],
        )
        .unwrap();
        let output = FloatingExpertProjector::new(DataType::F32).project_shared(0, &input, &weights).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2, 2, 2]));
        assert_eq!(output.elements::<f32>().unwrap(), vec![1.0, 2.0, 6.0, 6.0, -1.0, 0.0, 0.0, 2.0]);

        // The result has the compute data type of the projector.
        let narrow = FloatingExpertProjector::new(DataType::BF16).project_shared(0, &input, &weights).unwrap();
        assert_eq!(narrow.r#type().data_type(), DataType::BF16);
        assert_eq!(narrow.to_f64s(), vec![1.0, 2.0, 6.0, 6.0, -1.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn test_floating_expert_projector_project_grouped() {
        // One token, two experts with one output each, and two inputs per expert.
        let input =
            Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 2]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let weights =
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 2]), &[1.0f32, 1.0, 2.0, -1.0]).unwrap();
        let output = FloatingExpertProjector::new(DataType::F32).project_grouped(0, &input, &weights).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 2, 1]));
        assert_eq!(output.elements::<f32>().unwrap(), vec![3.0, 2.0]);
    }

    #[test]
    fn test_block_scaled_expert_projector_new() {
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let projector = BlockScaledExpertProjector::new(&projections, 2, DataType::F32, random_state(1));
        assert_eq!(projector.format(0), BlockScaledFormat::Nvfp4);
        assert_eq!(projector.format(1), BlockScaledFormat::Nvfp4);
        assert_eq!(projector.format(2), BlockScaledFormat::Mxfp8);
    }

    #[test]
    fn test_block_scaled_expert_projector_project_shared() {
        // The forward projection contracts exactly the values that the host codecs produce for both operands, for an
        // `NVFP4` layer (layer 0) and for an `MXFP8` layer (layer 1).
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let input = random_array(&[32, 32], 1);
        let weights = random_array(&[2, 32, 32], 2);
        for (layer, format) in [(0, BlockScaledFormat::Nvfp4), (1, BlockScaledFormat::Mxfp8)] {
            let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, random_state(3));
            let output = projector.project_shared(layer, &input, &weights).unwrap();
            assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [32, 2, 32]));
            let quantized_input = host_quantized(format, &input, 32, None);
            let quantized_weights = host_quantized(format, &weights, 32, Some(32 * 32));
            let mut expected = vec![0.0f32; 32 * 2 * 32];
            for token in 0..32 {
                for expert in 0..2 {
                    for output_index in 0..32 {
                        expected[(token * 2 + expert) * 32 + output_index] = (0..32)
                            .map(|index| {
                                quantized_input[token * 32 + index]
                                    * quantized_weights[(expert * 32 + output_index) * 32 + index]
                            })
                            .sum();
                    }
                }
            }
            assert_close(&output.elements::<f32>().unwrap(), &expected, 1e-5);
        }
    }

    #[test]
    fn test_block_scaled_expert_projector_project_grouped() {
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let input = random_array(&[32, 2, 32], 4);
        let weights = random_array(&[2, 32, 32], 5);
        let projector = BlockScaledExpertProjector::new(&projections, 0, DataType::BF16, random_state(6));
        let output = projector.project_grouped(0, &input, &weights).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [32, 2, 32]));

        // Quantization changes the projection only slightly, and it does change it.
        let floating = FloatingExpertProjector::new(DataType::F32).project_grouped(0, &input, &weights).unwrap();
        let output = output.to_f64s().into_iter().map(|value| value as f32).collect::<Vec<_>>();
        let floating = floating.elements::<f32>().unwrap();
        assert_ne!(output, floating);
        assert_close(&output, &floating, 0.05);
    }

    #[test]
    fn test_block_scaled_expert_projector_project_selected() {
        // Selecting experts before the quantizers preserves both formats and the order of the random draws.
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::BF16, random_state(7));
        let reference = BlockScaledExpertProjector::new(&projections, 1, DataType::BF16, random_state(7));
        let input = random_array(&[1, 32], 1);
        let shared = random_array(&[3, 32, 32], 2);
        let grouped = random_array(&[3, 32, 32], 3);
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        for layer in [0, 1] {
            let output = projector.project_selected_shared(layer, &input, &shared, &indices).unwrap();
            let expected = reference.project_shared(layer, &input, &shared.slice_axis(0, 0, 3, 2).unwrap()).unwrap();
            assert_eq!(output, expected);
            assert_eq!(
                projector.project_selected_grouped(layer, &output, &grouped, &indices).unwrap(),
                reference.project_grouped(layer, &expected, &grouped.slice_axis(0, 0, 3, 2).unwrap()).unwrap(),
            );
            assert_eq!(projector.random_state, reference.random_state);
        }
    }

    #[test]
    fn test_block_scaled_expert_projector_differentiation() {
        // The gradients of the sum of a projection are close to the gradients through the quantized forward inputs
        // (i.e., the sums over the other input), because the backward pass quantizes them again to `MXFP8` without
        // bias. Every gradient value sums up to 64 stochastically rounded values, whose rounding noise the tolerance
        // covers.
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let input = random_array(&[32, 32], 7);
        let weights = random_array(&[2, 32, 32], 8);
        let gradient = |seed: u64| {
            differentiate_at((input.clone(), weights.clone()))
                .with_captures(random_state(seed))
                .gradient(|(input, weights), random_state| {
                    let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, random_state);
                    projector.project_shared(0, &input, &weights)?.reduce(&[0, 1, 2], ReductionKind::Sum)
                })
                .unwrap()
        };
        let (input_gradient, weights_gradient) = gradient(9);
        assert_eq!(input_gradient.r#type(), input.r#type());
        assert_eq!(weights_gradient.r#type(), weights.r#type());

        let quantized_input = host_quantized(BlockScaledFormat::Nvfp4, &input, 32, None);
        let quantized_weights = host_quantized(BlockScaledFormat::Nvfp4, &weights, 32, Some(32 * 32));
        let expected_input_gradient = (0..32 * 32)
            .map(|index| (0..2 * 32).map(|row| quantized_weights[row * 32 + index % 32]).sum::<f32>())
            .collect::<Vec<_>>();
        let expected_weights_gradient = (0..2 * 32 * 32)
            .map(|index| (0..32).map(|token| quantized_input[token * 32 + index % 32]).sum::<f32>())
            .collect::<Vec<_>>();
        assert_close(&input_gradient.elements::<f32>().unwrap(), &expected_input_gradient, 0.1);
        assert_close(&weights_gradient.elements::<f32>().unwrap(), &expected_weights_gradient, 0.1);

        // Stochastic rounding is reproducible for one generator state and differs between states.
        assert_eq!(gradient(9), (input_gradient.clone(), weights_gradient.clone()));
        assert_ne!(gradient(10), (input_gradient, weights_gradient));
    }

    #[test]
    fn test_block_scaled_expert_projector_differentiation_unaligned_tokens() {
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let input = random_array(&[16, 32], 7);
        let weights = random_array(&[2, 32, 32], 8);
        let gradient = differentiate_at((input, weights)).with_captures(random_state(1)).gradient(
            |(input, weights), random_state| {
                let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, random_state);
                projector.project_shared(0, &input, &weights)?.reduce(&[0, 1, 2], ReductionKind::Sum)
            },
        );
        assert!(gradient.is_err_and(|error| {
            error.to_string().contains("left free extent 16 is not a positive multiple of block size 32")
        }));
    }

    #[test]
    fn test_quantized_expert_projector_new() {
        assert_eq!(QuantizedExpertProjector::new(DataType::BF16).output_type, DataType::BF16);
    }

    #[test]
    fn test_quantized_expert_projector_project_shared() {
        let projector = QuantizedExpertProjector::new(DataType::BF16);
        let shared = random_array(&[1, 2], 1);
        assert!(matches!(
            projector.project_shared(0, &shared, &projection_weights()),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected quantized weights for the shared projection in layer 0"
        ));
    }

    #[test]
    fn test_quantized_expert_projector_project_grouped() {
        let projector = QuantizedExpertProjector::new(DataType::BF16);
        let grouped = random_array(&[1, 3, 2], 2);
        assert!(matches!(
            projector.project_grouped(1, &grouped, &projection_weights()),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected quantized weights for the grouped projection in layer 1"
        ));
    }

    #[test]
    fn test_quantized_expert_projector_project_quantized() {
        // Four-over-six maps 1 and 0.75 to 4 and 3 exactly. With the low nibble first, `0x2a` gives weights -1 and 1,
        // so the first output is `(-1 + 0.75) · 2 · 0.5 = -0.25`. Each expert has two rows and one outer scale.
        let projector = QuantizedExpertProjector::new(DataType::F32);
        let mut values = vec![0.0f32; 16];
        values[..2].copy_from_slice(&[1.0, 0.75]);
        let shared = Array::matrix(1, 16, values).unwrap();
        let mut bytes = vec![0; 3 * 2 * 8];
        bytes[0] = 0x2a;
        bytes[8] = 0x42;
        bytes[32] = 0x6a;
        bytes[40] = 0xae;
        let weights = Array::new(ArrayType::new_static(DataType::U8, [3, 2, 8]), bytes).unwrap();
        let scales =
            Array::new(ArrayType::new_static(DataType::F8E4M3FN, [3, 2, 1]), vec![0x40, 0x38, 0x38, 0x38, 0x48, 0x40])
                .unwrap();
        let outer =
            Array::from_elements(ArrayType::new_static(DataType::F32, [3, 1, 1]), &[0.5f32, 3.0, 0.25]).unwrap();
        let all = projector.project_quantized(0, &shared, &weights, &scales, Some(&outer), None).unwrap();
        assert_eq!(all.elements::<f32>().unwrap(), vec![-0.25, 1.25, 0.0, 0.0, 2.0, -2.375]);

        // Selecting nonadjacent experts must gather both sets of scales with the weights.
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        let selected = projector.project_quantized(0, &shared, &weights, &scales, Some(&outer), Some(&indices));
        assert_eq!(selected, Ok(all.slice_axis(1, 0, 3, 2).unwrap()));
        assert!(matches!(
            projector.project_quantized(0, &shared, &weights, &scales, None, None),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected `NVFP4` weights with per-expert scales or `MXFP8` weights in layer 0"
        ));
    }

    #[test]
    fn test_quantized_expert_projector_project_quantized_mxfp8() {
        // The first and last experts multiply by 0.5 and 4 after applying their block scales. Rounding the activation
        // scale up to 2 preserves 480, which would saturate at 448 with a scale of 1.
        let projector = QuantizedExpertProjector::new(DataType::BF16);
        let mut values = vec![0.0f32; 2 * 2 * 32];
        values[0] = 480.0;
        values[32] = 3.0;
        values[64] = -2.0;
        values[96] = 4.0;
        let grouped = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2, 32]), &values).unwrap();
        let mut bytes = vec![0; 3 * 32];
        bytes[0] = 0x38;
        bytes[64] = 0x40;
        let weights = Array::new(ArrayType::new_static(DataType::F8E4M3FN, [3, 1, 32]), bytes).unwrap();
        let scales = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [3, 1, 1]), vec![126, 127, 128]).unwrap();
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        let output = projector.project_quantized(1, &grouped, &weights, &scales, None, Some(&indices)).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2, 2, 1]));
        assert_eq!(output.to_f64s(), vec![240.0, 12.0, -1.0, 16.0]);

        // A missing scale must fail before gathering can clip a selected index to the last available scale.
        let scales = scales.slice_axis(0, 0, 2, 1).unwrap();
        assert!(matches!(
            projector.project_quantized(1, &grouped, &weights, &scales, None, Some(&indices)),
            Err(ProgramError::InvalidArgument { message })
                if message == "incompatible expert weights or block scales for 32 inputs in layer 1"
        ));
    }
}
