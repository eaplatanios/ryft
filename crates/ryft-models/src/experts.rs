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
//! [Routed execution](ExpertProjector::project_routed) receives the selected indices and weights for both
//! projections together. The floating implementation groups token rows by expert for multi-token inputs. The packed
//! implementation selects each token's experts before unpacking. The portable fallback traces one pair of
//! contractions per token. A backend can implement this method to process all rows in one launch. Training can
//! contract all experts at once to retain a fixed token dimension for the block-scaled backward pass.
//!
//! The default XLA lowering expands each ragged dot into a masked dense product over all experts. On backends
//! with native support, select `RaggedDotLoweringStrategy::Instruction` to preserve the grouped contraction.

use ryft_checkpoints::codecs::NVFP4_BLOCK_SIZE;
use ryft_core::{
    Abs, Add, ArrayMemberType, ArrayOperations, ArrayType, BlockQuantize, BlockQuantizedValue, BlockScaleFormat,
    BlockScaleRule, BlockScaledDot, BlockScaledDotConfiguration, BlockScaledDotResidualPolicy, BlockScaledDotResiduals,
    Broadcast, Clamp, Compare, CompositeCallContext, CompositeVjp, ConvertElementType, CustomRuleDefinition, DataType,
    Div, Domain, DomainTracer, DomainTracingContext, Dot, DotDimensionNumbers, Fill, Floor, Gather,
    GatherDimensionNumbers, GatherMode, GatherOptions, Iota, ManualVariationAlignment, Mul, ProgramError,
    RaggedDotDimensionNumbers, Random, Reduce, ReductionKind, Rem, Reshape, ScaledDot, ScaledDotOperation,
    ScatterDimensionNumbers, ScatterMode, ScatterOptions, ScatterReductionKind, Select, SortDirection, StagingContext,
    Sub, SymbolicZeroVjp, Transpose, Typed, Value, block_scaled_dot,
};

use crate::layers::static_shape;
use crate::sequences::validate_indices;

// TODO(eaplatanios): Review this module.

/// Scaling a row maximum to `6 · 256` leaves room for a block scale of `384` when the four-over-six rule chooses the
/// smaller element magnitude `4`.
const NVFP4_ACTIVATION_DENOMINATOR: f64 = 6.0 * 256.0;

/// Borrowed weights of one projection, indexed by expert. Both projections in a routed call must use the same
/// representation. Packed weights and their scales are selected together.
#[derive(Clone, Debug)]
pub enum ExpertProjection<'o, V> {
    /// Floating-point weights of shape `[experts, outputs, inputs]`.
    Floating(&'o V),

    /// Fixed weights and scales in the layout of [`ExpertProjector::project_quantized`].
    Quantized {
        /// Packed `NVFP4` bytes or `MXFP8` elements.
        elements: &'o V,

        /// One scale per block of consecutive inputs.
        scales: &'o V,

        /// One outer scale per expert for `NVFP4`.
        global_scale: Option<&'o V>,
    },
}

impl<V: ArrayOperations> ExpertProjection<'_, V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the logical matrix stack shape, accounting for the two elements in each packed `NVFP4` byte.
    fn shape(&self) -> Result<[usize; 3], ProgramError> {
        let (weights, packed) = match self {
            ExpertProjection::Floating(weights) => (*weights, false),
            ExpertProjection::Quantized { elements, .. } => {
                (*elements, elements.r#type().as_array_type()?.data_type() == DataType::U8)
            }
        };
        let &[experts, outputs, width] = static_shape(weights)?.as_slice() else {
            return Err(ProgramError::InvalidArgument { message: "expected rank-3 expert weights".to_string() });
        };
        let inputs = width.checked_mul(if packed { 2 } else { 1 }).ok_or_else(|| ProgramError::InvalidArgument {
            message: "packed expert input width overflows".to_string(),
        })?;
        Ok([experts, outputs, inputs])
    }
}

/// Contraction of activations with the stacked projection matrices of routed experts. Implementations choose the
/// numerical precision of the contraction and of its gradients. Refer to the [module documentation](self) for the
/// provided implementations.
pub trait ExpertProjector<V> {
    /// Returns whether this projector expects packed weights with scales. The default expects floating-point
    /// weights. A binding checks the representation before computing any projections.
    #[inline]
    fn supports_quantized(&self) -> bool {
        false
    }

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
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let _ = (input, weights);
        Err(ProgramError::InvalidArgument {
            message: format!("expected quantized weights for the shared projection in layer {layer}"),
        })
    }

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
    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        let _ = (input, weights);
        Err(ProgramError::InvalidArgument {
            message: format!("expected quantized weights for the grouped projection in layer {layer}"),
        })
    }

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

    /// Contracts the selected experts and returns their summed outputs at the data type and shape of `input`.
    /// The default implementation evaluates both projections one token at a time. An implementation may instead
    /// group routes, read resident weights directly or fuse the two projections.
    ///
    /// # Parameters
    ///
    ///   - `visit`: Pair of the position in the execution schedule and the physical layer index. Repeated
    ///     visits to the same layer can use distinct random keys for training.
    ///   - `input`: Shared activations of shape `[tokens, hidden]`.
    ///   - `indices`: Valid `i32` expert identifiers of shape `[tokens, selected]` in ascending order per token.
    ///   - `routing`: The corresponding normalized `f32` route weights.
    ///   - `active`: Boolean mask of shape `[tokens, 1]`. Inactive tokens return zeros. Omit for all active tokens.
    ///   - `projections`: Gate and up projection followed by the down projection.
    ///   - `activate`: Maps the first projection's outputs and route weights to the second projection's inputs.
    ///     Each input is a matrix with one row per route. Weights have one column. Return one row per route,
    ///     with zeros for zero weights so that dense training can omit unselected contributions.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for out-of-range active indices, incompatible shapes or weights, or a failed
    /// contraction.
    fn project_routed(
        &self,
        visit: (usize, usize),
        input: &V,
        indices: &V,
        routing: &V,
        active: Option<&V>,
        projections: [ExpertProjection<'_, V>; 2],
        activate: &dyn Fn(&V, &V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError>
    where
        V: ArrayOperations,
        V::Type: ArrayMemberType,
    {
        project_rows(self, visit.1, input, indices, routing, active, projections, activate)
    }
}

impl<V, X: ExpertProjector<V> + ?Sized> ExpertProjector<V> for &X {
    #[inline]
    fn supports_quantized(&self) -> bool {
        (*self).supports_quantized()
    }

    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        (*self).project_shared(layer, input, weights)
    }

    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        (*self).project_grouped(layer, input, weights)
    }

    fn project_selected_shared(&self, layer: usize, input: &V, weights: &V, indices: &V) -> Result<V, ProgramError>
    where
        V: Typed<Type: ArrayMemberType> + Gather + Reshape,
    {
        (*self).project_selected_shared(layer, input, weights, indices)
    }

    fn project_selected_grouped(&self, layer: usize, input: &V, weights: &V, indices: &V) -> Result<V, ProgramError>
    where
        V: Typed<Type: ArrayMemberType> + Gather + Reshape,
    {
        (*self).project_selected_grouped(layer, input, weights, indices)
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
        (*self).project_quantized(layer, input, elements, scales, global_scale, indices)
    }

    fn project_routed(
        &self,
        visit: (usize, usize),
        input: &V,
        indices: &V,
        routing: &V,
        active: Option<&V>,
        projections: [ExpertProjection<'_, V>; 2],
        activate: &dyn Fn(&V, &V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError>
    where
        V: ArrayOperations,
        V::Type: ArrayMemberType,
    {
        (*self).project_routed(visit, input, indices, routing, active, projections, activate)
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

    fn project_routed(
        &self,
        visit: (usize, usize),
        input: &V,
        indices: &V,
        routing: &V,
        active: Option<&V>,
        projections: [ExpertProjection<'_, V>; 2],
        activate: &dyn Fn(&V, &V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError>
    where
        V::Type: ArrayMemberType,
    {
        let (_, layer) = visit;

        // A single token never repeats an expert. Gather its small selection before converting the weights
        // and avoid grouping and ungrouping a batch of one.
        if matches!(static_shape(input)?.as_slice(), [0 | 1, _]) {
            return project_rows(self, layer, input, indices, routing, active, projections, activate);
        }

        let layout = RouteLayout::new(input, indices, routing, active, &projections)?;
        let [ExpertProjection::Floating(gate_up), ExpertProjection::Floating(down)] = projections else {
            return Err(ProgramError::InvalidArgument {
                message: format!("projector does not support quantized weights in layer {layer}"),
            });
        };
        let indices = match active {
            Some(active) => active.select(indices, &indices.fill_like(layout.experts as i32)?)?,
            None => indices.clone(),
        };
        let groups = ExpertGroups::new(&indices, layout.experts)?;

        let rows = groups.dispatch(input)?.convert_element_type(self.compute_type)?;
        let output = groups.project(&rows, &gate_up.convert_element_type(self.compute_type)?)?;
        let routing = routing.reshape([groups.tokens * groups.selected, 1])?.gather_axis(
            &groups.order,
            0,
            GatherMode::PromiseInBounds,
        )?;
        let activation = activate(&output, &routing)?;
        layout.validate_activation(&activation, groups.tokens * groups.selected)?;
        let activation = activation.convert_element_type(self.compute_type)?;
        let output = groups.project(&activation, &down.convert_element_type(self.compute_type)?)?;
        groups
            .restore(&output)?
            .convert_element_type(DataType::F32)?
            .reduce(&[1], ReductionKind::Sum)?
            .convert_element_type(input.r#type().as_array_type()?.data_type())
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
    /// Returns the activation format shared by training and inference.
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
type ProjectionInputs<C> = (DomainTracer<C>, DomainTracer<C>, [Vec<DomainTracer<C>>; 4]);

/// Retained block-scaled projection functions for a backend [`Domain`] `C`, one for every combination of
/// [`BlockScaledFormat`] and input layout. The functions own their differentiation rules, so they are created once
/// (e.g., before a training step is compiled) and shared by every [`BlockScaledExpertProjector`] of that domain.
pub struct BlockScaledProjections<C: Domain<Type = ArrayType>>
where
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
{
    /// Projections of shared inputs, for `NVFP4` and for `MXFP8`.
    shared: [BlockScaledDot<C>; 2],

    /// Projections of grouped inputs, for `NVFP4` and for `MXFP8`.
    grouped: [BlockScaledDot<C>; 2],
}

impl<C: Domain<Type = ArrayType>> BlockScaledProjections<C>
where
    C::Constant: 'static,
    C::Operation: 'static + From<ScaledDotOperation>,
    DomainTracer<C>: Abs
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
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>
        + Fill<f64, DomainTracer<C>>
        + Iota<DomainTracer<C>>,
{
    /// Creates the block-scaled projection functions of domain `C`.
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
/// needs a number of outputs that is a multiple of 32. Inactive rows keep their positions on the token axis and
/// contribute zero to both contractions. For inference with packed weights, use [`QuantizedExpertProjector`].
///
/// # Stochastic Rounding
///
/// A projector receives a fresh key per training step, for example from [`Random::split_rng_key`]. The counter
/// is reserved for the projections in this step. [`ExpertProjector::project_routed`] keys
/// stochastic rounding by the position in the execution schedule and the projection within that visit. Replaying
/// a visit with the same state therefore reproduces its rounding, even if other visits run in a different order.
/// The individual projection methods use the physical layer index as their visit.
pub struct BlockScaledExpertProjector<'o, C: Domain<Type = ArrayType>, V>
where
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
{
    /// Retained projection functions.
    projections: &'o BlockScaledProjections<C>,

    /// Number of leading layers whose projections use `NVFP4`.
    nvfp4_layer_count: usize,

    /// Data type of the results of the projections.
    output_type: DataType,

    /// Generator state shared by all visits within this training step.
    random_state: V,
}

impl<'o, C: Domain<Type = ArrayType>, V> BlockScaledExpertProjector<'o, C, V>
where
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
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
        projections: &'o BlockScaledProjections<C>,
        nvfp4_layer_count: usize,
        output_type: DataType,
        random_state: V,
    ) -> Self {
        Self { projections, nvfp4_layer_count, output_type, random_state }
    }

    /// Returns the [`BlockScaledFormat`] of the projections of `layer`.
    #[inline]
    pub fn format(&self, layer: usize) -> BlockScaledFormat {
        if layer < self.nvfp4_layer_count { BlockScaledFormat::Nvfp4 } else { BlockScaledFormat::Mxfp8 }
    }
}

impl<C, V, Call> ExpertProjector<V> for BlockScaledExpertProjector<'_, C, V>
where
    C: Domain<Type = ArrayType>,
    C::Constant: 'static,
    C::Operation: 'static,
    DomainTracer<C>: 'static,
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
    V: ArrayOperations<Type = ArrayType> + Value<Domain = Call> + ManualVariationAlignment<ArrayType> + Random,
    Call: CompositeCallContext<Type = ArrayType, Value = V, Constant = C::Constant, Operation = C::Operation>,
    CustomRuleDefinition<Call::Constant, Call::Operation>: CompositeVjp<
            SymbolicZeroVjp<
                C::Constant,
                C::Operation,
                ProjectionInputs<C>,
                DomainTracer<C>,
                BlockScaledDotResiduals<DomainTracer<C>>,
            >,
            DomainTracer<C>,
            ProjectionInputs<C>,
            DomainTracer<C>,
        >,
{
    fn project_shared(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        self.project(layer, layer, false, input, weights)
    }

    fn project_grouped(&self, layer: usize, input: &V, weights: &V) -> Result<V, ProgramError> {
        self.project(layer, layer, true, input, weights)
    }

    fn project_routed(
        &self,
        (visit, layer): (usize, usize),
        input: &V,
        indices: &V,
        routing: &V,
        active: Option<&V>,
        projections: [ExpertProjection<'_, V>; 2],
        activate: &dyn Fn(&V, &V) -> Result<V, ProgramError>,
    ) -> Result<V, ProgramError> {
        // The backward pass quantizes along the token axis. Keep its full extent even for masked batches
        // and experts with only a few selected rows.
        let layout = RouteLayout::new(input, indices, routing, active, &projections)?;
        if layout.tokens == 0 {
            return input.zero_like();
        }
        let [ExpertProjection::Floating(gate_up), ExpertProjection::Floating(down)] = projections else {
            return Err(ProgramError::InvalidArgument {
                message: format!("projector does not support quantized weights in layer {layer}"),
            });
        };

        let rows = layout.tokens.checked_mul(layout.experts).ok_or_else(|| ProgramError::InvalidArgument {
            message: format!("expert activation row count overflows in layer {layer}"),
        })?;
        let (input, routing) = match active {
            Some(mask) => (mask.select(input, &input.zero_like()?)?, mask.select(routing, &routing.zero_like()?)?),
            None => (input.clone(), routing.clone()),
        };
        let routing = dense_weights(&layout.indices, &routing, layout.experts)?.reshape([rows, 1])?;
        let output = self.project(layer, visit, false, &input, gate_up)?.reshape([rows, layout.gate_up])?;
        let activation = activate(&output, &routing)?;
        layout.validate_activation(&activation, rows)?;
        let activation = activation.reshape([layout.tokens, layout.experts, layout.intermediate])?;
        let output = self.project(layer, visit, true, &activation, down)?;

        // Mask the output too. Otherwise an unrelated token's cotangent can set the quantization scale for
        // an entire block of this expert's weight gradient. A selected route can have a zero weight and still
        // need its routing gradient, so derive membership from the indices.
        let selected = match active {
            Some(mask) => mask.convert_element_type(DataType::I32)?.broadcast_to([layout.tokens, layout.selected])?,
            None => layout.indices.one_like()?,
        };
        let selected = dense_weights(&layout.indices, &selected, layout.experts)?
            .convert_element_type(DataType::Boolean)?
            .reshape([layout.tokens, layout.experts, 1])?;
        selected
            .select(&output, &output.zero_like()?)?
            .convert_element_type(DataType::F32)?
            .reduce(&[1], ReductionKind::Sum)?
            .convert_element_type(input.r#type().data_type())
    }
}

impl<C, V, Call> BlockScaledExpertProjector<'_, C, V>
where
    C: Domain<Type = ArrayType>,
    C::Constant: 'static,
    C::Operation: 'static,
    DomainTracer<C>: 'static,
    DomainTracingContext<C>: StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
    V: ArrayOperations<Type = ArrayType> + Value<Domain = Call> + ManualVariationAlignment<ArrayType> + Random,
    Call: CompositeCallContext<Type = ArrayType, Value = V, Constant = C::Constant, Operation = C::Operation>,
    CustomRuleDefinition<Call::Constant, Call::Operation>: CompositeVjp<
            SymbolicZeroVjp<
                C::Constant,
                C::Operation,
                ProjectionInputs<C>,
                DomainTracer<C>,
                BlockScaledDotResiduals<DomainTracer<C>>,
            >,
            DomainTracer<C>,
            ProjectionInputs<C>,
            DomainTracer<C>,
        >,
{
    /// Contracts either the shared or the grouped activations, with a distinct random key for each projection.
    fn project(&self, layer: usize, visit: usize, grouped: bool, input: &V, weights: &V) -> Result<V, ProgramError> {
        let input_shape = static_shape(input)?;
        let weights_shape = static_shape(weights)?;
        if input_shape.len() != 2 + usize::from(grouped)
            || weights_shape.len() != 3
            || input_shape.contains(&0)
            || weights_shape.contains(&0)
        {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected nonempty rank-{} activations and rank-3 expert weights in layer {layer}",
                    2 + usize::from(grouped),
                ),
            });
        }

        // ThreeFry and Philox both store the low word of the counter at index one. Each split consumes one
        // invocation. Assign two successive counters per visit without advancing mutable state during tracing.
        let offset = visit.checked_mul(2).ok_or_else(|| ProgramError::InvalidArgument {
            message: format!("expert visit {visit} overflows the generator counter"),
        })? + usize::from(grouped);
        let indices = self.random_state.iota_like(0, DataType::I32)?;
        let counter = indices.equal(&indices.one_like()?)?;
        let offset = counter.select(&self.random_state.fill_like(offset as u64)?, &self.random_state.zero_like()?)?;
        let (_, mut call_states) = Add::add(&self.random_state, &offset)?.split_rng_key(1)?;
        let input = input.convert_element_type(DataType::F32)?;
        let weights = weights.convert_element_type(DataType::F32)?;

        // `NVFP4` activations have one global scale per row (i.e., per token, and per expert for grouped inputs), and
        // `NVFP4` weights have one per expert. `MXFP8` has no global scales.
        let (input_scales, weights_scales) = match self.format(layer) {
            BlockScaledFormat::Nvfp4 => (
                Some(global_scales(&input, &[input_shape.len() - 1], NVFP4_ACTIVATION_DENOMINATOR)?),
                Some(global_scales(&weights, &[1, 2], 2688.0)?),
            ),
            BlockScaledFormat::Mxfp8 => (None, None),
        };
        let projections = if grouped { &self.projections.grouped } else { &self.projections.shared };
        let output = projections[self.format(layer) as usize]
            .call(input, weights, input_scales, weights_scales, None, Some(call_states.remove(0)))?
            .convert_element_type(self.output_type)?;

        // A grouped contraction places the batch dimension (experts) before the token dimension.
        if grouped { output.transpose([1, 0, 2]) } else { Ok(output) }
    }
}

/// Projects activations against fixed `NVFP4` or `MXFP8` weights during inference. Use
/// [`ExpertProjector::project_quantized`] to pass the weights with their scales. Selecting experts gathers the
/// corresponding scales and element bytes together, before any `NVFP4` bytes are split into pairs of elements.
///
/// Only the activations are quantized. For `NVFP4`, the four-over-six decision follows the checkpoint
/// [codec](ryft_checkpoints::codecs::encode_nvfp4), including the order of the `f32` reconstruction and error sums.
/// The backend must support `f64` division to round the row and block scale quotients to `f32`.
///
/// [`ScaledDot`] contracts the activations with the original weight codes and block scales, accumulates in `f32` and
/// applies the global scales. The backend determines whether the contraction uses a native block-scaled matrix
/// product. For gradients, train with floating-point master weights and [`BlockScaledExpertProjector`] instead.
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
    #[inline]
    fn supports_quantized(&self) -> bool {
        true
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
                        "expected `NVFP4` weights with per-expert scales or `MXFP8` weights in layer {layer}",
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
        if inputs == 0
            || experts == 0
            || outputs == 0
            || !inputs.is_multiple_of(format.block_size())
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
        let input = if format.has_global_scale() {
            quantize_nvfp4_activations(&input, &input_shape)?
        } else {
            input.block_quantize_with_options(
                format.block_size(),
                format.element_type(),
                format.scale_type(),
                format.scale_rule(),
                -1,
                None,
                None,
            )?
        };

        let output = if input_shape.len() == 2 {
            // Stacking the experts' rows makes this a single matrix product without replicating the shared input. Each
            // expert's global scale follows all its rows into the flattened output axis.
            let rows = selected.checked_mul(outputs).ok_or_else(|| ProgramError::InvalidArgument {
                message: format!("expert projection row count overflows in layer {layer}"),
            })?;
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

/// Groups selected token and expert pairs once for both projections. Only activations move into expert order.
/// The projection matrices stay in their original stack, even when many tokens choose the same expert.
pub(crate) struct ExpertGroups<V> {
    /// Number of input rows.
    tokens: usize,

    /// Number of experts selected by each row.
    selected: usize,

    /// Flattened token and slot indices in expert order.
    order: V,

    /// Number of rows assigned to each expert, including empty experts.
    sizes: V,
}

impl<V: ArrayOperations> ExpertGroups<V>
where
    V::Type: ArrayMemberType,
{
    /// Groups the `i32` expert indices of shape `[tokens, selected]`. An index equal to `expert_count` marks
    /// an inactive route. Those routes sort last, outside the groups contracted by each ragged dot.
    pub(crate) fn new(indices: &V, expert_count: usize) -> Result<Self, ProgramError> {
        let &[tokens, selected] = static_shape(indices)?.as_slice() else {
            return Err(ProgramError::InvalidArgument { message: "expected a matrix of expert indices".to_string() });
        };
        if selected == 0
            || selected > expert_count
            || expert_count > i32::MAX as usize
            || tokens > (i32::MAX as usize) / selected
        {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "cannot route {tokens} tokens to {selected} of {expert_count} experts with `i32` indices",
                ),
            });
        }

        let indices = indices.reshape([tokens * selected])?;
        let slots = indices.iota_like(0, DataType::I32)?;
        let order = V::sort(&[indices.clone(), slots], 0, SortDirection::Ascending)?.remove(1);

        // Count routes with a histogram instead of comparing every selected slot to every expert.
        let zeros = indices.zero_like()?.reduce(&[0], ReductionKind::Sum)?.broadcast_to([expert_count])?;
        let sizes =
            zeros.scatter_axis(&indices, &indices.one_like()?, 0, ScatterReductionKind::Add, ScatterMode::Drop)?;
        Ok(Self { tokens, selected, order, sizes })
    }

    /// Copies each input row to its selected experts in group order.
    pub(crate) fn dispatch(&self, input: &V) -> Result<V, ProgramError> {
        let rows = Div::div(&self.order, &self.order.fill_like(self.selected as i32)?)?;
        input.gather_axis(&rows, 0, GatherMode::PromiseInBounds)
    }

    /// Contracts each group with its matrix from the stack of shape `[experts, outputs, inputs]`.
    pub(crate) fn project(&self, input: &V, weights: &V) -> Result<V, ProgramError> {
        let dimensions = DotDimensionNumbers::new(vec![1], vec![2], Vec::new(), Vec::new());
        input.ragged_dot(weights, &self.sizes, &RaggedDotDimensionNumbers::new(dimensions, 0, Some(0)))
    }

    /// Restores the output rows to shape `[tokens, selected, outputs]` in their original slot order.
    pub(crate) fn restore(&self, input: &V) -> Result<V, ProgramError> {
        let &[_, outputs] = static_shape(input)?.as_slice() else {
            return Err(ProgramError::InvalidArgument { message: "expected a matrix of expert outputs".to_string() });
        };
        input
            .zero_like()?
            .scatter_axis(&self.order, input, 0, ScatterReductionKind::Add, ScatterMode::PromiseInBounds)?
            .reshape([self.tokens, self.selected, outputs])
    }
}

/// Extents shared by the two projections. Inactive rows carry safe gather and scatter indices.
struct RouteLayout<V> {
    /// Number of input rows, including masked rows.
    tokens: usize,

    /// Number of expert slots per row.
    selected: usize,

    /// Number of matrices in each stack.
    experts: usize,

    /// Output width of the first projection.
    gate_up: usize,

    /// Input width of the second projection.
    intermediate: usize,

    /// Expert index per slot. Masked positions contain zero.
    indices: V,
}

impl<V: ArrayOperations> RouteLayout<V>
where
    V::Type: ArrayMemberType,
{
    /// Checks the compact route layout before gathering any rows or binding a contraction.
    fn new(
        input: &V,
        indices: &V,
        routing: &V,
        active: Option<&V>,
        projections: &[ExpertProjection<'_, V>; 2],
    ) -> Result<Self, ProgramError> {
        let &[tokens, selected] = static_shape(indices)?.as_slice() else {
            return Err(ProgramError::InvalidArgument { message: "expected a matrix of expert indices".to_string() });
        };
        let input_shape = static_shape(input)?;
        if selected == 0
            || indices.r#type().as_array_type()?.data_type() != DataType::I32
            || !matches!(input_shape.as_slice(), [count, _] if *count == tokens)
            || static_shape(routing)? != [tokens, selected]
            || routing.r#type().as_array_type()?.data_type() != DataType::F32
        {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected input rows and compact expert routes compatible with shape [{tokens}, {selected}]"
                ),
            });
        }

        if let Some(active) = active
            && (static_shape(active)? != [tokens, 1]
                || active.r#type().as_array_type()?.data_type() != DataType::Boolean)
        {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected a Boolean expert mask of shape [{tokens}, 1]"),
            });
        }

        let [experts, gate_up, hidden] = projections[0].shape()?;
        let [count, outputs, intermediate] = projections[1].shape()?;
        if selected > experts
            || count != experts
            || hidden != input_shape[1]
            || outputs != hidden
            || hidden == 0
            || gate_up == 0
            || intermediate == 0
        {
            return Err(ProgramError::InvalidArgument {
                message: "incompatible expert projections for the routed inputs".to_string(),
            });
        }

        // Check the compact selection once before the histogram or either gather. A negative index would sort
        // before the first group but be dropped from its count, shifting assignments even for valid rows.
        let indices = match active {
            Some(mask) => mask.select(indices, &indices.zero_like()?)?,
            None => indices.clone(),
        };
        validate_indices(&indices, experts, "active route outside the expert stack")?;
        Ok(Self { tokens, selected, experts, gate_up, intermediate, indices })
    }

    /// Checks the matrix before reshaping so an activation cannot silently move channels between routes.
    fn validate_activation(&self, activation: &V, rows: usize) -> Result<(), ProgramError> {
        if static_shape(activation)? != [rows, self.intermediate] {
            return Err(ProgramError::InvalidArgument {
                message: format!("expected expert activations of shape [{rows}, {}]", self.intermediate),
            });
        }
        Ok(())
    }
}

/// Portable implementation for projectors that can read individual tokens' selected weights.
fn project_rows<V: ArrayOperations, X: ExpertProjector<V> + ?Sized>(
    projector: &X,
    layer: usize,
    input: &V,
    indices: &V,
    routing: &V,
    active: Option<&V>,
    projections: [ExpertProjection<'_, V>; 2],
    activate: &dyn Fn(&V, &V) -> Result<V, ProgramError>,
) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let layout = RouteLayout::new(input, indices, routing, active, &projections)?;
    let (tokens, selected) = (layout.tokens, layout.selected);
    if tokens == 0 {
        return input.zero_like();
    }

    // Limit the temporary expanded weights to a single token. Each projection receives the same sorted slots
    // so the second contraction and the reduction visit experts in the order used by the dense reference.
    let [gate_up, down] = projections;
    let mut rows = Vec::with_capacity(tokens);
    for token in 0..tokens {
        let row = input.slice_axis(0, token, token + 1, 1)?;
        let indices = layout.indices.index_axis(0, token, false)?;
        let routing = routing.index_axis(0, token, false)?.reshape([selected, 1])?;
        let output = match gate_up {
            ExpertProjection::Floating(weights) => projector.project_selected_shared(layer, &row, weights, &indices)?,
            ExpertProjection::Quantized { elements, scales, global_scale } => {
                projector.project_quantized(layer, &row, elements, scales, global_scale, Some(&indices))?
            }
        };
        let activation = activate(&output.index_axis(0, 0, false)?, &routing)?;
        layout.validate_activation(&activation, selected)?;
        let activation = activation.reshape([1, selected, layout.intermediate])?;
        let output = match down {
            ExpertProjection::Floating(weights) => {
                projector.project_selected_grouped(layer, &activation, weights, &indices)?
            }
            ExpertProjection::Quantized { elements, scales, global_scale } => {
                projector.project_quantized(layer, &activation, elements, scales, global_scale, Some(&indices))?
            }
        };
        rows.push(output.convert_element_type(DataType::F32)?.reduce(&[1], ReductionKind::Sum)?);
    }

    let output = V::concatenate(rows.iter(), 0)?.convert_element_type(input.r#type().as_array_type()?.data_type())?;
    match active {
        Some(active) => active.select(&output, &output.zero_like()?),
        None => Ok(output),
    }
}

/// Gathers the scores of the selected experts in each token's own row.
pub(crate) fn selected_scores<V: ArrayOperations>(scores: &V, indices: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let &[tokens, selected] = static_shape(indices)?.as_slice() else {
        return Err(ProgramError::InvalidArgument { message: "expected a matrix of expert indices".to_string() });
    };
    scores.gather(
        &indices.reshape([tokens, selected, 1])?,
        &GatherDimensionNumbers::new(Vec::new(), vec![1], vec![1]).with_batching_dimensions(vec![(0, 0)]),
        &[1, 1],
        &GatherOptions::new(),
    )
}

/// Expands the selected weights to one column per expert for diagnostics and block-scaled training.
pub(crate) fn dense_weights<V: ArrayOperations>(indices: &V, routing: &V, experts: usize) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let &[tokens, selected] = static_shape(indices)?.as_slice() else {
        return Err(ProgramError::InvalidArgument { message: "expected a matrix of expert indices".to_string() });
    };
    let zero = routing.zero_like()?.reduce(&[0, 1], ReductionKind::Sum)?;
    zero.broadcast_to([tokens, experts])?.scatter(
        &indices.reshape([tokens, selected, 1])?,
        routing,
        &ScatterDimensionNumbers::new(Vec::new(), vec![1], vec![1]).with_batching_dimensions(vec![0], vec![0]),
        ScatterReductionKind::Add,
        &ScatterOptions::new(),
    )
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
    Div::div(&amax, &amax.fill_like(denominator)?)?.maximum(&amax.fill_like(f32::MIN_POSITIVE)?)
}

/// Quantizes each row of a validated `f32` activation tensor in blocks of 16, following the checkpoint codec.
fn quantize_nvfp4_activations<V: ArrayOperations>(
    input: &V,
    shape: &[usize],
) -> Result<BlockQuantizedValue<V>, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let axis = shape.len() - 1;
    let mut scale_shape = shape.to_vec();
    scale_shape[axis] /= NVFP4_BLOCK_SIZE;
    let mut block_shape = scale_shape.clone();
    block_shape.push(NVFP4_BLOCK_SIZE);
    let input = input.reshape(block_shape.as_slice())?;
    let magnitude = input.abs()?;
    let maximum = magnitude.reduce(&[axis + 1], ReductionKind::Max)?;
    let amax = maximum.reduce(&[axis], ReductionKind::Max)?.expand_dimensions(axis)?;

    // A GPU can replace f32 division with multiplication by a rounded reciprocal. Round the quotient
    // explicitly before narrowing it so that a compiler cannot fold the casts back into an f32 division.
    let divide = |numerator: f64, denominator: &V| {
        let denominator = denominator.convert_element_type(DataType::F64)?;
        let quotient = Div::div(&denominator.fill_like(numerator)?, &denominator)?;
        let rounded = quotient.reduce_precision(11, 23)?.convert_element_type(DataType::F32)?;
        rounded.minimum(&rounded.fill_like(f32::MAX)?)
    };

    // These factors round separately. Reusing the outer scale as the decoder changes midpoint decisions.
    let encoder = divide(NVFP4_ACTIVATION_DENOMINATOR, &amax)?;
    let decoder = divide(1., &encoder)?.broadcast_to(scale_shape.as_slice())?;
    let outer = Mul::mul(&amax, &amax.fill_like(1.0 / NVFP4_ACTIVATION_DENOMINATOR)?)?;
    let reconstruction = outer.expand_dimensions(axis + 1)?.broadcast_to(block_shape.as_slice())?;

    let candidate = |reciprocal: f32| -> Result<_, ProgramError> {
        let factor = Mul::mul(&encoder, &encoder.fill_like(reciprocal)?)?.broadcast_to(scale_shape.as_slice())?;
        let scale = Mul::mul(&maximum, &factor)?.minimum(&maximum.fill_like(448f32)?)?;
        let scale = round_nvfp4(&scale, 3, 1. / 64.)?;
        let inverse = divide(1., &Mul::mul(&scale, &decoder)?)?;
        let inverse = inverse.expand_dimensions(axis + 1)?.broadcast_to(block_shape.as_slice())?;
        let values = Mul::mul(&input, &inverse)?;
        let values = values.clamp(&values.fill_like(-6f32)?, &values.fill_like(6f32)?)?;
        let elements = round_nvfp4(&values, 1, 1.)?;

        // The reconstruction has the input's sign. Comparing magnitudes keeps the final multiply from
        // fusing with the subtraction, which can change the winner when the errors nearly tie.
        let expanded = scale.expand_dimensions(axis + 1)?.broadcast_to(block_shape.as_slice())?;
        let decoded = Mul::mul(&Mul::mul(&elements, &expanded)?, &reconstruction)?;
        let mut error = Sub::sub(&decoded.abs()?, &magnitude)?.abs()?;

        // Pair adjacent errors explicitly. A general reduction can regroup additions as the batch size changes.
        let mut width = NVFP4_BLOCK_SIZE;
        while width > 1 {
            error = Add::add(&error.slice_axis(axis + 1, 0, width, 2)?, &error.slice_axis(axis + 1, 1, width, 2)?)?;
            width /= 2;
        }
        Ok((scale, elements, error))
    };
    let (six, six_elements, six_error) = candidate(1. / 6.)?;
    let (four, four_elements, four_error) = candidate(0.25)?;
    let choose_four = four_error.less_than(&six_error)?;
    let elements = choose_four.broadcast_to(block_shape)?.select(&four_elements, &six_elements)?.reshape(shape)?;
    let scales = choose_four.reshape(scale_shape)?.select(&four, &six)?;
    Ok(BlockQuantizedValue {
        elements: elements.convert_element_type(DataType::F4E2M1FN)?,
        scales: scales.convert_element_type(DataType::F8E4M3FN)?,
        global_scale: Some(outer),
    })
}

/// Rounds saturated values to the element or scale grid in `f32`. Below the smallest normal magnitude
/// the spacing is constant. Explicit rounding keeps the error calculation independent of cast folding.
fn round_nvfp4<V: ArrayOperations>(values: &V, mantissa_bits: u32, minimum_normal: f32) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let factor = values.fill_like((1 << mantissa_bits) as f32 / minimum_normal)?;
    let subnormal = Div::div(&Mul::mul(values, &factor)?.round()?, &factor)?;
    let small = values.abs()?.less_than(&values.fill_like(minimum_normal)?)?;
    small.select(&subnormal, &values.reduce_precision(8, mantissa_bits)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_checkpoints::codecs::{decode_mxfp8, decode_nvfp4, encode_mxfp8, encode_nvfp4};
    use ryft_checkpoints::{Nvfp4OuterScale, Nvfp4ScaleSelection};
    use ryft_core::{
        Array, ArrayOperation, AssertionError, EagerContext, OneLike, RandomAlgorithm, Slice, TypeError,
        differentiate_at,
    };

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
    fn test_expert_projector_supports_quantized() {
        let floating = FloatingExpertProjector::new(DataType::F32);
        let packed = QuantizedExpertProjector::new(DataType::BF16);
        let projectors: [&dyn ExpertProjector<Array>; 2] = [&floating, &packed];
        assert!(!projectors[0].supports_quantized());
        assert!(projectors[1].supports_quantized());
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
    fn test_expert_projector_project_routed() {
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input = Array::matrix(0, 2, Vec::<f32>::new()).unwrap();
        let indices = Array::matrix(0, 1, Vec::<i32>::new()).unwrap();
        let routing = Array::matrix(0, 1, Vec::<f32>::new()).unwrap();
        let weights = projection_weights();
        let down = weights.transpose([0, 2, 1]).unwrap();
        let project = |routing: &Array| {
            projector.project_routed(
                (0, 0),
                &input,
                &indices,
                routing,
                None,
                [ExpertProjection::Floating(&weights), ExpertProjection::Floating(&down)],
                &|_, _| panic!("empty batch must skip both projections"),
            )
        };
        assert_eq!(project(&routing), Ok(input.clone()));
        assert_eq!(
            project(&Array::matrix(1, 1, vec![1.0f32]).unwrap()),
            Err(ProgramError::InvalidArgument {
                message: "expected input rows and compact expert routes compatible with shape [0, 1]".to_string(),
            }),
        );
    }

    #[test]
    fn test_expert_projector_project_routed_bounds() {
        let projector = FloatingExpertProjector::new(DataType::F32);
        let weights = projection_weights();
        let down = weights.transpose([0, 2, 1]).unwrap();

        // A single-token gather would clip the upper bound. A negative index in a batch would move the next
        // token into a different expert's group.
        for indices in [vec![3i32], vec![-1, 1]] {
            let tokens = indices.len();
            let error = projector
                .project_routed(
                    (0, 0),
                    &random_array(&[tokens, 2], 1),
                    &Array::matrix(tokens, 1, indices).unwrap(),
                    &Array::matrix(tokens, 1, vec![1f32; tokens]).unwrap(),
                    None,
                    [ExpertProjection::Floating(&weights), ExpertProjection::Floating(&down)],
                    &Mul::mul,
                )
                .unwrap_err();
            assert!(matches!(
                error.downcast_custom::<AssertionError>(),
                Some(AssertionError::Failed { message, .. }) if message == "active route outside the expert stack",
            ));
        }
    }

    #[test]
    fn test_expert_projector_project_routed_shapes() {
        let weights = projection_weights();
        let project = |down: &Array| {
            FloatingExpertProjector::new(DataType::F32).project_routed(
                (0, 0),
                &random_array(&[1, 2], 1),
                &Array::matrix(1, 1, vec![0i32]).unwrap(),
                &Array::matrix(1, 1, vec![1f32]).unwrap(),
                None,
                [ExpertProjection::Floating(&weights), ExpertProjection::Floating(down)],
                &Mul::mul,
            )
        };
        assert!(matches!(
            project(&random_array(&[3, 4, 1], 2)),
            Err(ProgramError::InvalidArgument { message })
                if message == "incompatible expert projections for the routed inputs",
        ));
        assert!(matches!(
            project(&random_array(&[3, 2, 2], 2)),
            Err(ProgramError::InvalidArgument { message }) if message == "expected expert activations of shape [1, 2]",
        ));
    }

    #[test]
    fn test_floating_expert_projector_new() {
        assert_eq!(FloatingExpertProjector::new(DataType::BF16).compute_type, DataType::BF16);
    }

    #[test]
    fn test_floating_expert_projector_compute_type() {
        assert_eq!(FloatingExpertProjector::new(DataType::F32).compute_type(), DataType::F32);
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
    fn test_floating_expert_projector_project_routed() {
        // Two tokens share expert 2. Expert 1 has no active routes and the third token has no active experts.
        let projector = FloatingExpertProjector::new(DataType::F32);
        let input = Array::matrix(3, 1, vec![2.0f32, 3.0, 5.0]).unwrap();
        let indices = Array::matrix(3, 2, vec![0i32, 2, 2, 3, -1, 4]).unwrap();
        let routing = Array::matrix(3, 2, vec![0.25f32, 0.75, 0.5, 0.5, 0.5, 0.5]).unwrap();
        let active = Array::matrix(3, 1, vec![true, true, false]).unwrap();
        let weights =
            Array::from_elements(ArrayType::new_static(DataType::F32, [4, 1, 1]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = projector
            .project_routed(
                (0, 0),
                &input,
                &indices,
                &routing,
                Some(&active),
                [ExpertProjection::Floating(&weights), ExpertProjection::Floating(&weights)],
                &Mul::mul,
            )
            .unwrap();
        assert_eq!(output, Array::matrix(3, 1, vec![14.0f32, 37.5, 0.0]).unwrap());
    }

    #[test]
    fn test_block_scaled_expert_projector_new() {
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let projector = BlockScaledExpertProjector::new(&projections, 2, DataType::F32, random_state(1));
        assert_eq!(projector.nvfp4_layer_count, 2);
        assert_eq!(projector.output_type, DataType::F32);
        assert_eq!(projector.random_state, random_state(1));
    }

    #[test]
    fn test_block_scaled_expert_projector_format() {
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let projector = BlockScaledExpertProjector::new(&projections, 2, DataType::BF16, random_state(2));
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

        // Validate both ranks before reducing over the input or weight axes to compute global scales.
        let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, random_state(3));
        let scalar = Array::scalar(1.0f32).unwrap();
        for (input, weights) in [(&scalar, &weights), (&input, &scalar)] {
            assert_eq!(
                projector.project_shared(0, input, weights),
                Err(ProgramError::InvalidArgument {
                    message: "expected nonempty rank-2 activations and rank-3 expert weights in layer 0".to_string(),
                }),
            );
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
        // Selecting experts before the quantizers preserves both formats.
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::BF16, random_state(7));
        let input = random_array(&[1, 32], 1);
        let shared = random_array(&[3, 32, 32], 2);
        let grouped = random_array(&[3, 32, 32], 3);
        let indices = Array::vector(vec![0i32, 2]).unwrap();
        for layer in [0, 1] {
            let output = projector.project_selected_shared(layer, &input, &shared, &indices).unwrap();
            let expected = projector.project_shared(layer, &input, &shared.slice_axis(0, 0, 3, 2).unwrap()).unwrap();
            assert_eq!(output, expected);
            assert_eq!(
                projector.project_selected_grouped(layer, &output, &grouped, &indices).unwrap(),
                projector.project_grouped(layer, &expected, &grouped.slice_axis(0, 0, 3, 2).unwrap()).unwrap(),
            );
        }
    }

    #[test]
    fn test_block_scaled_expert_projector_project_routed() {
        // Two visits to a shared layer receive independent rounding noise. Replaying either one reproduces
        // its gradient even if the other visit was skipped.
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let input = random_array(&[32, 32], 17);
        let weights = random_array(&[1, 32, 32], 18);
        let indices = Array::matrix(32, 1, vec![0i32; 32]).unwrap();
        let routes = Array::matrix(32, 1, vec![1.0f32; 32]).unwrap();
        let active = Array::matrix(32, 1, (0..32).map(|row| row != 0).collect()).unwrap();
        let gradient = |visit| {
            differentiate_at(input.clone())
                .with_captures((random_state(19), weights.clone(), indices.clone(), routes.clone(), active.clone()))
                .gradient(|input, (state, weights, indices, routes, active)| {
                    let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, state);
                    projector
                        .project_routed(
                            (visit, 0),
                            &input,
                            &indices,
                            &routes,
                            Some(&active),
                            [ExpertProjection::Floating(&weights), ExpertProjection::Floating(&weights)],
                            &Mul::mul,
                        )?
                        .reduce(&[0, 1], ReductionKind::Sum)
                })
                .unwrap()
        };
        let first = gradient(0);
        assert_eq!(first.elements::<f32>().unwrap()[..32], [0.; 32]);
        assert_ne!(gradient(1), first);
        assert_eq!(gradient(0), first);
    }

    #[test]
    fn test_block_scaled_expert_projector_project_routed_masked_weight_gradients() {
        // The first row is padding and the second selects only expert one. Neither row's cotangent should
        // affect the shared quantization scale of the other rows in expert zero's weight gradient.
        let projections = BlockScaledProjections::<TestDomain>::new().unwrap();
        let gradient = |ignored| {
            let indices = Array::matrix(32, 1, (0..32).map(|row| i32::from(row == 1)).collect()).unwrap();
            let active = Array::matrix(32, 1, (0..32).map(|row| row != 0).collect()).unwrap();
            let seed = Array::matrix(32, 1, (0..32).map(|row| if row < 2 { ignored } else { 1f32 }).collect()).unwrap();
            let input = random_array(&[32, 32], 17);
            let gate = random_array(&[2, 32, 32], 18);
            differentiate_at(random_array(&[2, 32, 32], 19))
                .with_captures((random_state(20), input, gate, indices, active, seed))
                .gradient(|down, (state, input, gate, indices, active, seed)| {
                    let projector = BlockScaledExpertProjector::new(&projections, 1, DataType::F32, state);
                    let output = projector.project_routed(
                        (0, 0),
                        &input,
                        &indices,
                        &seed.one_like()?,
                        Some(&active),
                        [ExpertProjection::Floating(&gate), ExpertProjection::Floating(&down)],
                        &Mul::mul,
                    )?;
                    Mul::mul(&output, &seed)?.reduce(&[0, 1], ReductionKind::Sum)
                })
                .unwrap()
                .slice_axis(0, 0, 1, 1)
                .unwrap()
        };
        let expected = gradient(0.0);
        assert!(expected.elements::<f32>().unwrap().iter().any(|&value| value != 0.0));
        assert_eq!(gradient(1e12), expected);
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
        assert_eq!(
            gradient,
            Err(ProgramError::from(TypeError::invalid(
                "`block_scaled_dot` left free extent 16 is not a positive multiple of block size 32",
            ))
            .into()),
        );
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

    #[test]
    fn test_quantized_expert_projector_project_routed() {
        // Only the first channel is nonzero. The first and last experts double and quadruple it respectively
        // at each projection. The middle expert is the identity.
        let projector = QuantizedExpertProjector::new(DataType::F32);
        let mut bytes = vec![0; 3 * 32 * 32];
        for expert in 0..3 {
            bytes[expert * 32 * 32] = 0x38;
        }
        let elements = Array::new(ArrayType::new_static(DataType::F8E4M3FN, [3, 32, 32]), bytes).unwrap();
        let scales = Array::new(
            ArrayType::new_static(DataType::F8E8M0FNU, [3, 32, 1]),
            [vec![128; 32], vec![127; 32], vec![129; 32]].concat(),
        )
        .unwrap();
        let weights = ExpertProjection::Quantized { elements: &elements, scales: &scales, global_scale: None };

        let input = Array::matrix(3, 32, vec![1.0f32; 96]).unwrap();
        let indices = Array::matrix(3, 2, vec![0i32, 2, 1, 2, 0, 1]).unwrap();
        let routing = Array::matrix(3, 2, vec![0.25f32, 0.75, 0.5, 0.5, 0.5, 0.5]).unwrap();
        let active = Array::matrix(3, 1, vec![true, true, false]).unwrap();
        let output = projector
            .project_routed((0, 0), &input, &indices, &routing, Some(&active), [weights.clone(), weights], &Mul::mul)
            .unwrap();
        let mut expected = vec![0.0f32; 96];
        expected[0] = 13.0;
        expected[32] = 8.5;
        assert_eq!(output, Array::matrix(3, 32, expected).unwrap());
    }

    #[test]
    fn test_expert_groups_project_differentiation() {
        // Each selected expert contributes to the input gradient. Its weight accumulates only its own token rows.
        let input = Array::matrix(3, 1, vec![2.0f32, 3.0, 5.0]).unwrap();
        let indices = Array::matrix(3, 2, vec![2i32, 0, 2, 3, 4, 4]).unwrap();
        let weights =
            Array::from_elements(ArrayType::new_static(DataType::F32, [4, 1, 1]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let (input, weights) = differentiate_at((input, weights))
            .with_captures(indices)
            .gradient(|(input, weights), indices| {
                let groups = ExpertGroups::new(&indices, 4)?;
                let output = groups.project(&groups.dispatch(&input)?, &weights)?;
                groups.restore(&output)?.reduce(&[0, 1, 2], ReductionKind::Sum)
            })
            .unwrap();
        assert_eq!(input.elements::<f32>().unwrap(), vec![4.0, 7.0, 0.0]);
        assert_eq!(weights.elements::<f32>().unwrap(), vec![2.0, 0.0, 5.0, 3.0]);
    }

    #[test]
    fn test_selected_scores() {
        let scores = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let indices = Array::matrix(2, 2, vec![1i32, 0, 0, 2]).unwrap();
        assert_eq!(
            selected_scores(&scores, &indices).unwrap(),
            Array::matrix(2, 2, vec![2.0f32, 1.0, 4.0, 6.0]).unwrap()
        );
        let gradient = differentiate_at(scores)
            .with_captures(indices)
            .gradient(|scores, indices| selected_scores(&scores, &indices)?.reduce(&[0, 1], ReductionKind::Sum))
            .unwrap();
        assert_eq!(gradient.elements::<f32>().unwrap(), vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn test_quantize_nvfp4_activations() {
        // The first block ties with adjacent pairs but favors four with a left fold. The next row favors four
        // with adjacent pairs but ties with a left fold. Include a subnormal scale and an all-zero final row.
        let mut values = [0f32; 128];
        values[..8].copy_from_slice(&[8., 5., 6., 7., 1., 2., 5., 3.]);
        values[16] = -0.000_1;
        values[32..40].copy_from_slice(&[10., 2., 2., 5., 6., 1., 8., 1.]);

        // Computing 1536 / 3.25 as 1536 * (1 / 3.25) changes the second element from 0.5 to 1.
        values[64..69].copy_from_slice(&[3.25, 0.40625, 1.125, 1.125, 1.125]);
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2, 32]), &values).unwrap();
        let quantized = quantize_nvfp4_activations(&input, &[2, 2, 32]).unwrap();
        let outer = quantized.global_scale.unwrap().elements::<f32>().unwrap();
        let scales = quantized.scales.logical_bytes();
        let elements = quantized.elements.logical_bytes();
        for (index, row) in values.as_chunks::<32>().0.iter().enumerate() {
            let scale = Nvfp4OuterScale::for_activations(row);
            let (packed, expected) = encode_nvfp4(row, scale, Nvfp4ScaleSelection::FourOverSix).unwrap();
            assert_eq!(outer[index], scale.scale());
            assert_eq!(&scales[2 * index..2 * index + 2], expected.as_slice());
            let codes = packed.into_iter().flat_map(|pair| [pair & 15, pair >> 4]).collect::<Vec<_>>();
            assert_eq!(&elements[32 * index..32 * index + 32], codes.as_slice());
        }
    }
}
