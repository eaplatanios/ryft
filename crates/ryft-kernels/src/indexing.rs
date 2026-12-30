//! Dynamically positioned tile load and store operations over canonical reference views.
//!
//! A tile load reads and a tile store writes a fixed size window of a reference view whose start along each axis is a
//! runtime dimension value, so a kernel can access the tile that its grid point or loop iteration selects without
//! knowing the tile position statically. [`TileLoadOperation`] (i.e., the `tile_load` operation) reads a window as an
//! ordinary dense array, and an explicit [`BoundaryPolicy`] and padding value determine its contents where the window
//! extends beyond the edge of the source view. [`TileStoreOperation`] (i.e., the `tile_store` operation) writes a tile
//! array into a window of a destination view, and its [`BoundaryPolicy`] either requires the window to lie within the
//! destination view or clips the tile elements beyond its edge.
//!
//! # Inputs and Types
//!
//! The inputs of a tile load are the source reference, one dimension start per tile axis, and a rank-0 padding value
//! with the data type and memory placement of the source, followed by the bindings of the source transforms. The inputs
//! of a tile store are the destination reference, one dimension start per tile axis, and a tile value with the static
//! block shape, data type, and memory placement of the destination, followed by the bindings of the destination
//! transforms. In both operations, the transforms select a reference view before the tile window applies, and that view
//! must have a physical element data type and a static shape with the rank of the tile.
//!
//! For a tile load, the padding value must match the distributed dependencies and manual variation of the selected
//! source view even when the tile has rank-0 or a zero extent, and the dense result preserves the memory placement and
//! sharding metadata of the selected source view while clearing any physical layout. For a tile store, the tile value
//! must match the dimension shardings and reduction state of the selected destination view, while its manual variation
//! may be any subset of that of the destination view, and any physical layout of the destination view is preserved on
//! write. Masked tile loads and stores both reject non-empty axes sharded over explicit mesh axes larger than one,
//! whose clipped boundary slices could split a shard, and masked tile loads additionally require sum semantics for
//! pending reductions.
//!
//! # Boundary Semantics
//!
//! Each axis of the window starts at its dimension start and spans the tile extent. Under [`BoundaryPolicy::InBounds`],
//! every window must lie inside the accessed view, and interpretation fails otherwise. Under
//! [`BoundaryPolicy::Masked`], the window is clipped to the accessed view, so a tile load fills result elements beyond
//! its edge with the exact encoding of the padding value even when the clipped window is empty, whereas a tile store
//! writes only the clipped prefix of the tile value and leaves storage untouched when the clipped window is empty. Both
//! policies require the view extent and the exclusive window limit on each axis to fit [`MAX_DIMENSION_EXTENT`]. Eager
//! loads and stores validate every axis before reading or writing the clipped view. They wrap the same
//! [`BlockMappingError`](crate::BlockMappingError) as mapping evaluation in [`ProgramError::custom`]. A failure is
//! observable even when a loaded tile is unused or a clipped store window is empty. Each operation declares an ordered
//! assertion unless [`TileLoadOperation::with_input_types`] or [`TileStoreOperation::with_input_types`] proves that
//! every window is valid. Initialization validation conservatively requires the entire source view of a tile load to be
//! initialized, because the selected window is dynamic.
//!
//! # Authoring
//!
//! In a [`kernel`](ryft_macros::kernel) body, `let tiles = input.tiles(shape).pad(value);` captures a tile shape and
//! an optional padding value. Each `tiles.load(indices)` calls [`tile_load`](crate::KernelContextExtension::tile_load).
//! For a writable view, declare `let tiles = destination.tiles(shape);` and call `tiles.store(indices, value)` to stage
//! a [`tile_store`](crate::KernelContextExtension::tile_store). Use `tiles.atomic_accumulate(indices, value)` to
//! [atomically add](crate::KernelContextExtension::tile_atomic_accumulate) into an initialized tile. When the kernel
//! only adds contributions to a parameter, `tiles.reduce_sum(indices, value)` and its alias `tiles.sum(indices, value)`
//! permit [deferred reduction](crate::KernelContextExtension::tile_reduce_sum). These accesses operate on the view
//! selected by any preceding slices or indices. Declaring the view accesses no storage.
//!
//! All accesses take non-negative tile indices. Stores and loads with padding clamp each index to the number of tiles
//! covering its axis when its type does not already provide that bound, convert integer scalar indices into checked
//! dimension values (rejecting negative indices), and multiply each index by its tile extent to obtain an element
//! start. The clamp bounds the element starts so the staged access of an ordinary tiled kernel is proved free of the
//! window check. These accesses use [`BoundaryPolicy::Masked`]. A tile entirely outside the view yields only padding
//! on a load and writes nothing on a store. A tile load pads only beyond the view. If the view includes padding from
//! a masked parameter window, verification rejects the load. A tile store also clips writes to the valid part of that
//! window. The [initialization analysis](crate::initialization) cannot infer output coverage from a dynamically
//! positioned tile store, even if its indices happen to cover the destination at runtime.
//!
//! A load from a view without `pad` uses [`BoundaryPolicy::InBounds`] instead. It never clamps an index. The checked
//! conversion to a dimension value is bounded by the number of complete tiles, which proves that the window is valid.
//!
//! # Advanced Indexing
//!
//! This module defines no gather or scatter operations. Broadcast advanced indexing composes the existing
//! [`BroadcastOperation`](ryft_core::BroadcastOperation), [`ConcatenateOperation`](ryft_core::ConcatenateOperation),
//! [`GatherOperation`](ryft_core::GatherOperation), and [`ScatterOperation`](ryft_core::ScatterOperation). Broadcast
//! signed integer query components to a common shape, append their index vector axis, and then concatenate the
//! components. Use [`SelectOperation`](ryft_core::SelectOperation) to replace an inactive query with a negative index,
//! and [`GatherMode::Fill`](ryft_core::GatherMode::Fill) to fill loads or
//! [`ScatterMode::Drop`](ryft_core::ScatterMode::Drop) to drop stores. Negative indices never wrap to the opposite
//! array edge, and the explicit scalar fill of a gather preserves its exact encoding.
//!
//! Inside a kernel call, read the reference with [`ReferenceRead`](ryft_core::ReferenceRead) before gathering or
//! scattering, and publish the result with [`ReferenceWrite`](ryft_core::ReferenceWrite). This composition reads the
//! complete source window. Indexed stores are read-modify-write operations over the whole window and require an already
//! initialized destination, even when the selected indices happen to cover every element. Existing reference effects
//! enforce that contract and reject unordered overlapping mutable windows. The composition does not establish partial
//! write-only initialization or create an additional reference view representation. More selective reference effects
//! require a separate proof before admission, and an inactive query mask alone does not waive the initialization of the
//! whole window.

use std::borrow::Cow;
use std::fmt::Display;
use std::sync::LazyLock;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};
use thiserror::Error;

use ryft_core::macros::{check_count, check_types};
use ryft_core::programs::serialization::deserialize_bounded_records;
use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayReference, ArrayReferenceTransform, ArrayType, Context, DataType,
    EagerContext, EffectClass, EffectClasses, Effects, InterpretableOperation, InterpretationDriver,
    MAX_DIMENSION_EXTENT, MeshAxisType, Operation, OperationFormatter, Pad, PartiallyEvaluatableOperation,
    ProgramError, ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation, ReferenceEffect,
    ReferenceTransform, RegionInterface, Sharding, ShardingDimension, Slice, TypeError, Typed, UnreducedKind,
    infer_reference_view_type,
};

use crate::mappings::BoundaryPolicy;
use crate::memory::masked_atomic_add;

/// Failure to prove that a tile access can run without a runtime window check. Both
/// [loads](TileLoadOperation::validate_total_windows) and [stores](TileStoreOperation::validate_total_windows)
/// use this error.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum TileLoadWindowError {
    /// The operation's input types are invalid.
    #[error(transparent)]
    Type(#[from] TypeError),

    /// The input types are valid but their bounds do not prove that every window satisfies its boundary policy.
    #[error("{reason}")]
    Unproven { reason: &'static str },
}

/// Canonical operation name for [`TileLoadOperation`].
pub const TILE_LOAD_OPERATION_NAME: &str = "tile_load";

/// Reads a dynamically selected fixed size tile from a canonical reference as an ordinary dense array.
///
/// The inputs are the source reference, one checked dimension start per tile axis, and an explicit rank-0 padding value
/// with the data type and memory placement of the source, followed by the bindings of the source transforms, which
/// apply before the tile window. Under [`BoundaryPolicy::Masked`], the operation reads only a valid clipped reference
/// view, and every other result element contains the exact encoding of the padding value. No out-of-bounds reference is
/// constructed or accessed. Initialization validation conservatively requires the entire source view to be initialized,
/// because the selection is dynamic. The operation declares an ordered assertion for its window check unless
/// [`TileLoadOperation::with_input_types`] proves that check unnecessary.
///
/// Note that the wire record of a [`TileLoadOperation`] omits its source transforms, which a serialized program stores
/// with the reference accesses of the instruction and reattaches after decoding. A deserialized [`TileLoadOperation`]
/// is untrusted until type inference accepts it. Inference rejects a block extent that exceeds the canonical dimension
/// width, and it rejects an operation without a runtime window check whose input types do not prove every window valid.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileLoadOperation {
    /// Static logical shape of each result tile.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    block_shape: Vec<usize>,

    /// Whether coordinates outside the source are rejected or filled explicitly.
    boundary_policy: BoundaryPolicy,

    /// Ordered selections applied to the source before selecting the tile window.
    #[serde(skip)]
    transforms: Vec<ArrayReferenceTransform>,

    /// Whether execution must check the window of each axis. Initialized conservatively to `true` and refined by
    /// [`TileLoadOperation::with_input_types`].
    requires_runtime_assertion: bool,
}

impl TileLoadOperation {
    /// Creates a new [`TileLoadOperation`] by declaring a tile shape and boundary policy, checking each extent against
    /// the canonical dimension width. The operation initially retains a runtime window check. Use
    /// [`TileLoadOperation::with_input_types`] to remove it when the input types prove that every window is valid.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when any extent in `block_shape` exceeds [`MAX_DIMENSION_EXTENT`].
    pub fn new(block_shape: Vec<usize>, boundary_policy: BoundaryPolicy) -> Result<Self, TypeError> {
        if block_shape.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            )));
        }
        Ok(Self { block_shape, boundary_policy, transforms: Vec::new(), requires_runtime_assertion: true })
    }

    /// Replaces the source selections applied before the tile window.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns this [`TileLoadOperation`] with its runtime window check requirement recomputed from the provided input
    /// types, after validating the complete input signature.
    ///
    /// The source extent and the largest possible window limit on each axis must fit [`MAX_DIMENSION_EXTENT`]. Under
    /// [`BoundaryPolicy::InBounds`], that limit must also fit the source extent. When the bounds of the start types
    /// prove these conditions on every axis, the returned operation is free of [`EffectClass::OrderedAssertion`]. For
    /// example, a masked tile of extent 2 whose start has type `dimension<i * 2 ∈ [0, 3)>` is proved valid for any
    /// representable source extent. An in-bounds tile of extent 1 at the constant start 4 of an `f32[4]` source retains
    /// the check.
    ///
    /// An operation without the check rejects subsequent type inference requests that would require it, rather than
    /// silently changing its effects. Calling this function again recomputes the requirement for a different signature
    /// and can restore the check.
    ///
    /// # Errors
    ///
    /// Returns the [`TypeError`] of type inference when `input_types` is not a valid input signature.
    pub fn with_input_types(mut self, input_types: &[ArrayIrType]) -> Result<Self, TypeError> {
        self.requires_runtime_assertion = true;
        self.infer_output_types(input_types, &[])?;
        let source = self.source_type(input_types)?;
        self.requires_runtime_assertion = !self.boundary_policy.has_total_windows(
            &input_types[1..self.block_shape.len() + 1],
            &self.block_shape,
            source.shape(),
        );
        Ok(self)
    }

    /// Returns the fixed result shape.
    #[inline]
    pub fn block_shape(&self) -> &[usize] {
        &self.block_shape
    }

    /// Returns the boundary contract applied before reference access.
    #[inline]
    pub fn boundary_policy(&self) -> BoundaryPolicy {
        self.boundary_policy
    }

    /// Returns the transforms applied to the source reference before the tile window.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }

    /// Returns whether execution must check that the window of each axis fits the canonical dimension width and, under
    /// [`BoundaryPolicy::InBounds`], lies inside the source view.
    ///
    /// When `true`, the operation carries [`EffectClass::OrderedAssertion`], so a failing check is observable even when
    /// the loaded tile is unused. This is the conservative initial state, not a claim that a window is invalid.
    /// [`Self::with_input_types`] sets the flag to `false` when the input types prove every window valid.
    #[inline]
    pub fn requires_runtime_assertion(&self) -> bool {
        self.requires_runtime_assertion
    }

    /// Validates that the input types at this instruction prove every window valid under the boundary policy. Backends
    /// that cannot signal runtime window errors use this function before lowering a tile load.
    ///
    /// # Errors
    ///
    /// Returns [`TileLoadWindowError::Type`] when the input signature is invalid and [`TileLoadWindowError::Unproven`]
    /// when a valid signature still requires a runtime window check.
    pub fn validate_total_windows(&self, input_types: &[ArrayIrType]) -> Result<(), TileLoadWindowError> {
        if !self.clone().with_input_types(input_types)?.requires_runtime_assertion() {
            return Ok(());
        }

        let reason = match self.boundary_policy {
            BoundaryPolicy::InBounds => {
                "in-bounds tile loads require start bounds that prove the window lies inside the source view"
            }
            BoundaryPolicy::Masked => {
                "tile load start bounds must prove that the window limit fits the canonical dimension width"
            }
        };

        Err(TileLoadWindowError::Unproven { reason })
    }

    /// Returns the type of the source view that the transforms select, for a validated input signature.
    fn source_type(&self, input_types: &[ArrayIrType]) -> Result<ArrayType, TypeError> {
        let ArrayIrType::Reference(reference) = &input_types[0] else {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` first input must be an array reference",
            )));
        };
        infer_reference_view_type(
            reference.referent(),
            &self.transforms,
            &input_types[self.block_shape.len() + 2..].iter().collect::<Vec<_>>(),
            ReferenceAccessMode::Read,
        )
    }
}

impl Display for TileLoadOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for TileLoadOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        TILE_LOAD_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if self.block_shape.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            )));
        }

        let rank = self.block_shape.len();
        let binding_count = self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

        check_count!("input", input_types, rank + 2 + binding_count, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);

        let source = self.source_type(input_types)?;

        if matches!(source.data_type(), DataType::Token | DataType::Zero) {
            return Err(TypeError::invalid(format!(
                "`{}` source element data type `{}` must be physical",
                TILE_LOAD_OPERATION_NAME,
                source.data_type(),
            )));
        }

        let Some(source_shape) = source.static_shape() else {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source requires a static shape with the block rank",
            )));
        };

        if source.rank() != rank {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source requires a static shape with the block rank",
            )));
        }

        if input_types[1..rank + 1].iter().any(|r#type| !matches!(r#type, ArrayIrType::Dimension(_))) {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` starts must be canonical dimensions",
            )));
        }

        let ArrayIrType::Array(other) = &input_types[rank + 1] else {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` padding value must be a scalar array",
            )));
        };

        if other.rank() != 0 {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` padding value must be a scalar array but got `{other}`",
            )));
        }

        if other.data_type() != source.data_type() {
            return Err(TypeError::invalid(format!(
                "`{}` source data type `{}` does not match padding value data type `{}`",
                TILE_LOAD_OPERATION_NAME,
                source.data_type(),
                other.data_type(),
            )));
        }

        if other.memory() != source.memory() {
            return Err(TypeError::invalid(format!(
                "`{}` source and padding value must share one memory space but reside in `{}` and `{}`",
                TILE_LOAD_OPERATION_NAME,
                source.memory(),
                other.memory(),
            )));
        }

        if !self.requires_runtime_assertion
            && !self.boundary_policy.has_total_windows(&input_types[1..rank + 1], &self.block_shape, source.shape())
        {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            )));
        }

        if let (Some(source_sharding), Some(other_sharding)) = (source.sharding(), other.sharding())
            && source_sharding.mesh() != other_sharding.mesh()
        {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source and padding value must use the same mesh",
            )));
        }

        if source.unreduced_axes() != other.unreduced_axes() || source.reduced_axes() != other.reduced_axes() {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching reduced and unreduced mesh \
                 axes but got source type `{source}` and padding value type `{other}`",
            )));
        }

        if source.unreduced_kind() != other.unreduced_kind() {
            return Err(TypeError::invalid(format!(
                "`{}` source and padding value must have matching unreduced kinds but got `{}` and `{}`",
                TILE_LOAD_OPERATION_NAME,
                source.unreduced_kind(),
                other.unreduced_kind(),
            )));
        }

        if self.boundary_policy == BoundaryPolicy::Masked && source.unreduced_kind() != UnreducedKind::Sum {
            return Err(TypeError::invalid(format!(
                "`{}` with masked boundary policy does not support `{}`-unreduced inputs, \
                 so reduce them before loading",
                TILE_LOAD_OPERATION_NAME,
                source.unreduced_kind(),
            )));
        }

        if source.sharding().map(Sharding::varying_manual_axes).cloned().unwrap_or_default()
            != other.sharding().map(Sharding::varying_manual_axes).cloned().unwrap_or_default()
        {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching varying manual axes \
                 but got source type `{source}` and padding value type `{other}`",
            )));
        }

        if other.sharding().is_some() && source.sharding().is_none() {
            return Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` padding value type `{other}` cannot be sharded when source type \
                 `{source}` is unsharded",
            )));
        }

        if let Some(sharding) = source.sharding() {
            for (axis, (&source_extent, &block_extent)) in
                source_shape.dimensions().iter().zip(&self.block_shape).enumerate()
            {
                let ShardingDimension::Sharded(axis_names) = &sharding.dimensions()[axis] else {
                    continue;
                };

                let explicit_axis_product = axis_names
                    .iter()
                    .filter(|name| sharding.mesh().axis_type(name) == Some(MeshAxisType::Explicit))
                    .filter_map(|name| sharding.mesh().axis_size(name))
                    .product::<usize>();

                if self.boundary_policy == BoundaryPolicy::Masked && block_extent > 0 && explicit_axis_product > 1 {
                    return Err(TypeError::invalid(format!(
                        "`{TILE_LOAD_OPERATION_NAME}` with masked boundary policy cannot shard non-empty tile axis \
                         {axis} over explicit mesh axes of size {explicit_axis_product}",
                    )));
                }

                if source_extent != block_extent
                    && explicit_axis_product > 1
                    && block_extent % explicit_axis_product != 0
                {
                    return Err(TypeError::invalid(format!(
                        "`{TILE_LOAD_OPERATION_NAME}` on a dimension sharded over explicit mesh axes requires the \
                         block size ({block_extent}) at axis {axis} to be divisible by the mesh-axis product \
                         ({explicit_axis_product})",
                    )));
                }
            }
        }

        let output_type = ArrayType::new_static(source.data_type(), self.block_shape.clone())
            .with_memory(source.memory())
            .with_sharding(source.sharding().cloned())
            .map_err(|error| {
                TypeError::invalid(format!("`{TILE_LOAD_OPERATION_NAME}` output type is invalid: {error}"))
            })?;

        Ok(vec![ArrayIrType::Array(output_type)])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        // A failing window check is observable even when the loaded tile is unused, so it is an ordered assertion.
        static EFFECTS: LazyLock<[Effects; 2]> = LazyLock::new(|| {
            [EffectClasses::NONE, EffectClasses::single(EffectClass::OrderedAssertion)].map(|classes| {
                Effects::new(classes, vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }])
                    .unwrap()
            })
        });

        Cow::Borrowed(&EFFECTS[usize::from(self.requires_runtime_assertion)])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("block_shape", format_args!("{:?}", self.block_shape))?;
            operation.field("boundary", format_args!("{:?}", self.boundary_policy))?;
            if !self.transforms.is_empty() {
                operation.list("transforms", &self.transforms)?;
            }

            if self.requires_runtime_assertion {
                operation.field("requires_runtime_assertion", true)?;
            }
            Ok(())
        })
    }
}

impl ReferenceAccessOperation for TileLoadOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        self.block_shape.len() + 2
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            let start = self.base_input_count();
            ReferenceAccessDescriptor::new(
                &self.transforms,
                start..start + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
            )
        })
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        if input_index != 0 {
            return Err(ProgramError::InvalidArgument {
                message: format!("`{}` has no reference access at input {}", self.name(), input_index),
            });
        }
        Ok(self.clone().with_transforms(transforms))
    }
}

impl<O: Operation<Type = ArrayIrType>> InterpretableOperation<EagerContext<ArrayIrValue<Array>, O>>
    for TileLoadOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);
        let output_types =
            self.infer_output_types(&inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(), &[])?;

        // Inference returns one array output type and checks for a source reference, one dimension start per axis, and
        // a scalar padding array. Each input value reports the corresponding type variant.
        let rank = self.block_shape.len();
        let ArrayIrType::Array(output_type) = &output_types[0] else { unreachable!() };
        let ArrayIrValue::Reference(source) = &inputs[0] else { unreachable!() };
        let ArrayIrValue::Array(other) = &inputs[rank + 1] else { unreachable!() };

        let source = source.with_transforms(&self.transforms, &inputs[rank + 2..])?;
        let source_type = source.r#type();
        let shape = source_type.referent().static_shape().unwrap();

        let mut axes = Vec::with_capacity(self.block_shape.len());
        let mut padding = Vec::with_capacity(self.block_shape.len());

        for (axis, ((start, &block), &extent)) in
            inputs[1..rank + 1].iter().zip(&self.block_shape).zip(shape.dimensions()).enumerate()
        {
            let ArrayIrValue::Dimension(start) = start else { unreachable!() };
            let slice = self
                .boundary_policy
                .window_axis(axis, start.extent(), block, extent)
                .map_err(ProgramError::custom)?;
            padding.push((block - slice.size()) as i64);
            axes.push(slice);
        }

        let selected = source.with_transform(ArrayReferenceTransform::Slice { axes })?.read()?;
        let unsharded_selected = Array::new_unchecked(
            selected.r#type().as_ref().clone().with_sharding(None).unwrap(),
            selected.shared_storage_bytes().clone(),
        );
        let unsharded_other = Array::new_unchecked(
            other.r#type().as_ref().clone().with_sharding(None).unwrap(),
            other.shared_storage_bytes().clone(),
        );

        let padded = unsharded_selected.pad(&unsharded_other, &vec![0; rank], &padding, &vec![0; rank])?;
        let output = if padded.r#type().layout().is_none() {
            Array::new_unchecked(output_type.clone(), padded.shared_storage_bytes().clone())
        } else {
            Array::from_logical_bytes(output_type.clone(), &padded.logical_bytes())?
        };

        Ok(vec![ArrayIrValue::Array(output)])
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<TileLoadOperation>>> PartiallyEvaluatableOperation<C>
    for TileLoadOperation
{
}

/// Canonical operation name for [`TileStoreOperation`].
pub const TILE_STORE_OPERATION_NAME: &str = "tile_store";

/// Writes a tile array into a dynamically selected fixed size window of a canonical reference.
///
/// The inputs are the destination reference, one checked dimension start per tile axis, and a tile array whose static
/// shape equals the block shape and whose data type and memory placement match the destination, followed by the
/// bindings of the destination transforms, which apply before the tile window. Under [`BoundaryPolicy::Masked`], the
/// operation writes only the clipped prefix that intersects the destination view and leaves storage untouched when that
/// intersection is empty. No out-of-bounds reference is constructed or accessed. The operation declares an ordered
/// assertion for its window check unless [`TileStoreOperation::with_input_types`] proves that check unnecessary.
///
/// [`Self::with_atomic_add`] changes the write to an element-wise atomic addition.
/// The destination must already be initialized. Each addition has the ordering and device scope of
/// [`ReferenceAtomicAddUpdateOperation`](ryft_core::ReferenceAtomicAddUpdateOperation). Updates to different elements
/// can interleave.
///
/// [`Self::with_reduce_sum`] permits deferring the additions until the kernel completes. The destination must be a
/// read-write `F32` parameter accessed exclusively by such reductions. Each valid element receives every contribution
/// exactly once, starting from its entering value. Additions to one element can occur in any order and impose no
/// ordering on other memory accesses. Each addition rounds to nearest with ties to even. A backend may flush subnormal
/// inputs and results to signed zero. The interpreter uses ordinary atomic additions, preserving subnormals.
///
/// Note that the wire record of a [`TileStoreOperation`] omits its destination transforms, which a serialized program
/// stores with the reference accesses of the instruction and reattaches after decoding. A deserialized
/// [`TileStoreOperation`] is untrusted until type inference accepts it. Inference rejects a block extent that exceeds
/// the canonical dimension width, and it rejects an operation without a runtime window check whose input types do not
/// prove every window valid.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileStoreOperation {
    /// Static logical shape of each stored tile.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    block_shape: Vec<usize>,

    /// Whether coordinates outside the destination are rejected or clipped.
    boundary_policy: BoundaryPolicy,

    /// Ordered selections applied to the destination before selecting the tile window.
    #[serde(skip)]
    transforms: Vec<ArrayReferenceTransform>,

    /// Whether execution must check the window of each axis. Initialized conservatively to `true` and refined by
    /// [`TileStoreOperation::with_input_types`].
    requires_runtime_assertion: bool,

    /// How each selected element is updated. Positional records store this after the window check.
    #[serde(default)]
    mode: TileStoreMode,
}

impl TileStoreOperation {
    /// Creates a new [`TileStoreOperation`] by declaring a tile shape and boundary policy, checking each extent against
    /// the canonical dimension width. The operation initially retains a runtime window check. Use
    /// [`TileStoreOperation::with_input_types`] to remove it when the input types prove that every window is valid.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when any extent in `block_shape` exceeds [`MAX_DIMENSION_EXTENT`].
    pub fn new(block_shape: Vec<usize>, boundary_policy: BoundaryPolicy) -> Result<Self, TypeError> {
        if block_shape.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            )));
        }
        Ok(Self {
            block_shape,
            boundary_policy,
            transforms: Vec::new(),
            requires_runtime_assertion: true,
            mode: TileStoreMode::Store,
        })
    }

    /// Atomically adds each valid tile element to the corresponding destination element.
    #[inline]
    pub fn with_atomic_add(mut self) -> Self {
        self.mode = TileStoreMode::AtomicAdd;
        self
    }

    /// Adds each valid tile element to an `F32` parameter whose sum is observed only at kernel completion.
    #[inline]
    pub fn with_reduce_sum(mut self) -> Self {
        self.mode = TileStoreMode::ReduceSum;
        self
    }

    /// Replaces the destination selections applied before the tile window.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns this [`TileStoreOperation`] with its runtime window check requirement recomputed from the provided input
    /// types, after validating the complete input signature.
    ///
    /// The destination extent and the largest possible window limit on each axis must fit [`MAX_DIMENSION_EXTENT`].
    /// Under [`BoundaryPolicy::InBounds`], that limit must also fit the destination extent. When the bounds of the
    /// start types prove these conditions on every axis, the returned operation is free of
    /// [`EffectClass::OrderedAssertion`]. Otherwise, it retains that effect because its execution can fail.
    ///
    /// An operation without the check rejects subsequent type inference requests that would require it, rather than
    /// silently changing its effects. Calling this function again recomputes the requirement for a different signature
    /// and can restore the check.
    ///
    /// # Errors
    ///
    /// Returns the [`TypeError`] of type inference when `input_types` is not a valid input signature.
    pub fn with_input_types(mut self, input_types: &[ArrayIrType]) -> Result<Self, TypeError> {
        self.requires_runtime_assertion = true;
        self.infer_output_types(input_types, &[])?;
        let destination = self.destination_type(input_types)?;
        self.requires_runtime_assertion = !self.boundary_policy.has_total_windows(
            &input_types[1..self.block_shape.len() + 1],
            &self.block_shape,
            destination.shape(),
        );
        Ok(self)
    }

    /// Returns the fixed logical shape of the stored tile.
    #[inline]
    pub fn block_shape(&self) -> &[usize] {
        &self.block_shape
    }

    /// Returns the boundary contract applied before reference access.
    #[inline]
    pub fn boundary_policy(&self) -> BoundaryPolicy {
        self.boundary_policy
    }

    /// Returns whether this store atomically adds each valid element, including [reductions](Self::is_reduction).
    #[inline]
    pub fn is_atomic(&self) -> bool {
        self.mode != TileStoreMode::Store
    }

    /// Returns whether the additions may be deferred until the kernel completes.
    #[inline]
    pub fn is_reduction(&self) -> bool {
        self.mode == TileStoreMode::ReduceSum
    }

    /// Returns the transforms applied to the destination reference before the tile window.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }

    /// Returns whether execution must check that the window of each axis fits the canonical dimension width and, under
    /// [`BoundaryPolicy::InBounds`], lies inside the destination view.
    ///
    /// When `true`, the operation carries [`EffectClass::OrderedAssertion`], so a failing check is observable even when
    /// a clipped window writes no elements. This is the conservative initial state, not a claim that a window is
    /// invalid. [`Self::with_input_types`] sets the flag to `false` when the input types prove every window valid.
    #[inline]
    pub fn requires_runtime_assertion(&self) -> bool {
        self.requires_runtime_assertion
    }

    /// Validates that the input types at this instruction prove every window valid under the boundary policy. Backends
    /// that cannot signal runtime window errors use this function before lowering a tile store.
    ///
    /// # Errors
    ///
    /// Returns [`TileLoadWindowError::Type`] when the input signature is invalid and [`TileLoadWindowError::Unproven`]
    /// when a valid signature still requires a runtime window check.
    pub fn validate_total_windows(&self, input_types: &[ArrayIrType]) -> Result<(), TileLoadWindowError> {
        if !self.clone().with_input_types(input_types)?.requires_runtime_assertion() {
            return Ok(());
        }

        let reason = match self.boundary_policy {
            BoundaryPolicy::InBounds => {
                "in-bounds tile stores require start bounds that prove the window lies inside the destination view"
            }
            BoundaryPolicy::Masked => {
                "tile store start bounds must prove that the window limit fits the canonical dimension width"
            }
        };

        Err(TileLoadWindowError::Unproven { reason })
    }

    /// Returns the access mode used to validate the destination view.
    pub(crate) fn access_mode(&self) -> ReferenceAccessMode {
        if self.is_atomic() { ReferenceAccessMode::AtomicAccumulate } else { ReferenceAccessMode::Write }
    }

    /// Writes the prefix of `tile` selected by the clipped `target`. Atomic additions must exclude any padding in the
    /// enclosing parameter window. Ordinary stores can write its private padding because it is never published.
    pub(crate) fn store(
        &self,
        target: &ArrayReference<Array>,
        tile: &Array,
        validity: Option<&[bool]>,
    ) -> Result<(), ProgramError> {
        let rank = self.block_shape.len();
        let target_type = target.r#type().referent().clone();
        let valid_sizes = target_type.static_dimensions().unwrap();
        let sliced_tile = if valid_sizes == self.block_shape {
            Cow::Borrowed(tile)
        } else {
            Cow::Owned(tile.slice(&vec![0; rank], &valid_sizes, &vec![1; rank])?)
        };

        if self.is_atomic()
            && let Some(validity) = validity
        {
            return masked_atomic_add(target, &sliced_tile, validity);
        }

        let valid_tile = if target_type.layout().is_none() && sliced_tile.r#type().layout().is_none() {
            Array::new_unchecked(target_type, sliced_tile.shared_storage_bytes().clone())
        } else {
            Array::from_logical_bytes(target_type, &sliced_tile.logical_bytes())?
        };

        if self.is_atomic() { target.add_update(&valid_tile) } else { target.write(valid_tile) }
    }

    /// Returns the type of the destination view that the transforms select, for a validated input signature.
    fn destination_type(&self, input_types: &[ArrayIrType]) -> Result<ArrayType, TypeError> {
        let ArrayIrType::Reference(reference) = &input_types[0] else {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` first input must be an array reference",
            )));
        };
        infer_reference_view_type(
            reference.referent(),
            &self.transforms,
            &input_types[self.block_shape.len() + 2..].iter().collect::<Vec<_>>(),
            self.access_mode(),
        )
    }
}

impl Display for TileStoreOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Serialize for TileStoreOperation {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Positional binary formats need a slot for the mode. Ordinary stores omit it in JSON to preserve their
        // existing semantic keys.
        let include_mode = self.is_atomic() || !serializer.is_human_readable();
        let mut operation = serializer.serialize_struct("TileStoreOperation", 3 + usize::from(include_mode))?;
        operation.serialize_field("block_shape", &self.block_shape)?;
        operation.serialize_field("boundary_policy", &self.boundary_policy)?;
        operation.serialize_field("requires_runtime_assertion", &self.requires_runtime_assertion)?;
        if include_mode {
            operation.serialize_field("mode", &self.mode)?;
        }
        operation.end()
    }
}

impl Operation for TileStoreOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        TILE_STORE_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if self.block_shape.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            )));
        }

        let rank = self.block_shape.len();
        let binding_count = self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

        check_count!("input", input_types, rank + 2 + binding_count, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);

        let destination = self.destination_type(input_types)?;

        if matches!(destination.data_type(), DataType::Token | DataType::Zero) {
            return Err(TypeError::invalid(format!(
                "`{}` destination element data type `{}` must be physical",
                TILE_STORE_OPERATION_NAME,
                destination.data_type(),
            )));
        }

        if self.is_atomic() {
            if self.is_reduction() && destination.data_type() != DataType::F32 {
                return Err(TypeError::invalid(format!(
                    "`{TILE_STORE_OPERATION_NAME}` additive reductions require an F32 destination",
                )));
            }
            check_types!(@numeric, TILE_STORE_OPERATION_NAME, [destination.data_type()]);
            check_types!(@sum_unreduced, TILE_STORE_OPERATION_NAME, [&destination]);
        }

        let Some(destination_shape) = destination.static_shape() else {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` destination requires a static shape with the block rank",
            )));
        };

        if destination.rank() != rank {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` destination requires a static shape with the block rank",
            )));
        }

        if input_types[1..rank + 1].iter().any(|r#type| !matches!(r#type, ArrayIrType::Dimension(_))) {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` starts must be canonical dimensions",
            )));
        }

        let ArrayIrType::Array(tile) = &input_types[rank + 1] else {
            return Err(TypeError::invalid(format!("`{TILE_STORE_OPERATION_NAME}` tile value must be an array")));
        };

        if tile.static_shape().is_none_or(|shape| shape.dimensions() != self.block_shape.as_slice()) {
            return Err(TypeError::invalid(format!(
                "`{}` tile value shape `{}` must match block shape `{:?}`",
                TILE_STORE_OPERATION_NAME,
                tile.shape(),
                self.block_shape,
            )));
        }

        if tile.data_type() != destination.data_type() {
            return Err(TypeError::invalid(format!(
                "`{}` destination data type `{}` does not match tile value data type `{}`",
                TILE_STORE_OPERATION_NAME,
                destination.data_type(),
                tile.data_type(),
            )));
        }

        if tile.memory() != destination.memory() {
            return Err(TypeError::invalid(format!(
                "`{}` destination and tile value must share one memory space but reside in `{}` and `{}`",
                TILE_STORE_OPERATION_NAME,
                destination.memory(),
                tile.memory(),
            )));
        }

        if !self.requires_runtime_assertion
            && !self.boundary_policy.has_total_windows(
                &input_types[1..rank + 1],
                &self.block_shape,
                destination.shape(),
            )
        {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            )));
        }

        if let (Some(destination_sharding), Some(tile_sharding)) = (destination.sharding(), tile.sharding())
            && destination_sharding.mesh() != tile_sharding.mesh()
        {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` destination and tile value must use the same mesh",
            )));
        }

        if destination.unreduced_axes() != tile.unreduced_axes() || destination.reduced_axes() != tile.reduced_axes() {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching reduced and unreduced \
                 mesh axes but got destination type `{destination}` and tile value type `{tile}`",
            )));
        }

        if destination.unreduced_kind() != tile.unreduced_kind() {
            return Err(TypeError::invalid(format!(
                "`{}` destination and tile value must have matching unreduced kinds but got `{}` and `{}`",
                TILE_STORE_OPERATION_NAME,
                destination.unreduced_kind(),
                tile.unreduced_kind(),
            )));
        }

        if let Some(tile_sharding) = tile.sharding() {
            for axis in tile_sharding.varying_manual_axes() {
                if !destination.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains(axis)) {
                    return Err(TypeError::invalid(format!(
                        "`{TILE_STORE_OPERATION_NAME}` tile value type `{tile}` varies over manual axis `{axis}` that \
                         destination type `{destination}` does not vary over",
                    )));
                }
            }
        }

        if tile.sharding().is_some() && destination.sharding().is_none() {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` tile value type `{tile}` cannot be sharded when destination type \
                 `{destination}` is unsharded",
            )));
        }

        if (0..rank).any(|axis| {
            let destination_dimension = destination
                .sharding()
                .map_or(&ShardingDimension::Replicated, |sharding| &sharding.dimensions()[axis]);
            let tile_dimension =
                tile.sharding().map_or(&ShardingDimension::Replicated, |sharding| &sharding.dimensions()[axis]);
            destination_dimension != tile_dimension
        }) {
            return Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching dimension shardings but \
                 got destination type `{destination}` and tile value type `{tile}`",
            )));
        }

        if let Some(sharding) = destination.sharding() {
            for (axis, (&destination_extent, &block_extent)) in
                destination_shape.dimensions().iter().zip(&self.block_shape).enumerate()
            {
                let ShardingDimension::Sharded(axis_names) = &sharding.dimensions()[axis] else {
                    continue;
                };

                let explicit_axis_product = axis_names
                    .iter()
                    .filter(|name| sharding.mesh().axis_type(name) == Some(MeshAxisType::Explicit))
                    .filter_map(|name| sharding.mesh().axis_size(name))
                    .product::<usize>();
                if self.boundary_policy == BoundaryPolicy::Masked && block_extent > 0 && explicit_axis_product > 1 {
                    return Err(TypeError::invalid(format!(
                        "`{TILE_STORE_OPERATION_NAME}` with masked boundary policy cannot shard non-empty tile axis \
                         {axis} over explicit mesh axes of size {explicit_axis_product}",
                    )));
                }

                if destination_extent != block_extent
                    && explicit_axis_product > 1
                    && block_extent % explicit_axis_product != 0
                {
                    return Err(TypeError::invalid(format!(
                        "`{TILE_STORE_OPERATION_NAME}` on a dimension sharded over explicit mesh axes requires the \
                         block size ({block_extent}) at axis {axis} to be divisible by the mesh-axis product \
                         ({explicit_axis_product})",
                    )));
                }
            }
        }

        Ok(vec![])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        // Index by atomic access and then by the need for a runtime window check. A failing check is an ordered
        // assertion because the failure is observable even when clipping leaves the window empty.
        static EFFECTS: LazyLock<[[Effects; 2]; 2]> = LazyLock::new(|| {
            [ReferenceAccessMode::Write, ReferenceAccessMode::AtomicAccumulate].map(|mode| {
                [EffectClasses::NONE, EffectClasses::single(EffectClass::OrderedAssertion)].map(|classes| {
                    Effects::new(classes, vec![ReferenceEffect::Access { input_index: 0, mode }]).unwrap()
                })
            })
        });

        Cow::Borrowed(&EFFECTS[usize::from(self.is_atomic())][usize::from(self.requires_runtime_assertion)])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("block_shape", format_args!("{:?}", self.block_shape))?;
            operation.field("boundary", format_args!("{:?}", self.boundary_policy))?;
            if self.is_atomic() {
                operation.field("mode", format_args!("{:?}", self.mode))?;
            }

            if !self.transforms.is_empty() {
                operation.list("transforms", &self.transforms)?;
            }

            if self.requires_runtime_assertion {
                operation.field("requires_runtime_assertion", true)?;
            }
            Ok(())
        })
    }
}

impl ReferenceAccessOperation for TileStoreOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        self.block_shape.len() + 2
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            let start = self.base_input_count();
            ReferenceAccessDescriptor::new(
                &self.transforms,
                start..start + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
            )
        })
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        if input_index != 0 {
            return Err(ProgramError::InvalidArgument {
                message: format!("`{}` has no reference access at input {}", self.name(), input_index),
            });
        }
        Ok(self.clone().with_transforms(transforms))
    }
}

impl<O: Operation<Type = ArrayIrType>> InterpretableOperation<EagerContext<ArrayIrValue<Array>, O>>
    for TileStoreOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);

        self.infer_output_types(&inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(), &[])?;

        // Inference checks the destination reference, dimension starts, and array tile in these same inputs. Each value
        // reports a type with the matching enum variant.
        let rank = self.block_shape.len();
        let ArrayIrValue::Reference(destination) = &inputs[0] else { unreachable!() };
        let ArrayIrValue::Array(tile) = &inputs[rank + 1] else { unreachable!() };

        let selected = destination.with_transforms(&self.transforms, &inputs[rank + 2..])?;
        let selected_type = selected.r#type();
        let shape = selected_type.referent().static_shape().unwrap();

        let mut axes = Vec::with_capacity(rank);
        for (axis, ((start, &block), &extent)) in
            inputs[1..rank + 1].iter().zip(&self.block_shape).zip(shape.dimensions()).enumerate()
        {
            let ArrayIrValue::Dimension(start) = start else { unreachable!() };
            let slice = self
                .boundary_policy
                .window_axis(axis, start.extent(), block, extent)
                .map_err(ProgramError::custom)?;
            axes.push(slice);
        }

        if axes.iter().any(|axis| axis.size() == 0) {
            return Ok(vec![]);
        }

        let target = selected.with_transform(ArrayReferenceTransform::Slice { axes })?;
        self.store(&target, tile, None)?;

        Ok(vec![])
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<TileStoreOperation>>> PartiallyEvaluatableOperation<C>
    for TileStoreOperation
{
}

/// Update and ordering contract of a tile store.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
enum TileStoreMode {
    /// Overwrites each selected destination element with the corresponding tile element.
    #[default]
    Store,

    /// Atomically adds each valid tile element with device-scoped sequential consistency.
    AtomicAdd,

    /// Adds each valid tile element to an `F32` parameter whose sum is observable only at kernel completion.
    ReduceSum,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayIrOperation, ArrayOperation, ArrayReferenceTransformIndex, ArraySliceAxis,
        BroadcastOperation, ConcatenateOperation, Dimension, DimensionBounds, DimensionError, DimensionType,
        DimensionValue, DotOperation, GatherDimensionNumbers, GatherMode, GatherOperation, InstructionId, Layout,
        LogicalMesh, Memory, MeshAxis, Placeholder, ProgramBuilder, ReferenceReadOperation, ReferenceRoot,
        ReferenceType, ReferenceWriteOperation, ScatterDimensionNumbers, ScatterMode, ScatterOperation,
        ScatterReductionKind, SelectOperation, StridedLayout, check_operation_type_inference,
    };

    use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
    use crate::grids::Grid;
    use crate::initialization::{KernelInitializationError, RegionRefKernelInitializationExtension};
    use crate::mappings::BlockMappingError;
    use crate::operations::KernelOperation;
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Builds a kernel without a grid that broadcasts its row queries, its column queries, and its mask to one shape,
    /// gathers the selected elements of its `i32[3, 4]` source, which it accesses as `access` says, into its output,
    /// and scatters them back into the source after adding 100. A masked query selects the row -1, so the gather fills
    /// its element with -7 and the scatter drops its update.
    fn advanced_index_definition(access: KernelParameterAccess) -> KernelDefinition {
        let source_type = ArrayType::new_static(DataType::I32, [3, 4]);
        let query_type = ArrayType::new_static(DataType::I32, [2, 3]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(source_type, access).unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 1]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [1, 3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::Boolean, [2, 3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(query_type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let component_type = ArrayType::new_static(DataType::I32, [2, 3, 1]);
        let sentinel = builder
            .add_constant(ArrayIrValue::Array(Array::from_elements(component_type.clone(), &[-1i32; 6]).unwrap()));
        let increment = builder.add_constant(ArrayIrValue::Array(Array::matrix(2, 3, vec![100i32; 6]).unwrap()));
        let values = inputs[..4]
            .iter()
            .map(|&input| {
                builder
                    .add_instruction(
                        ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
                        vec![],
                        vec![input],
                        None,
                    )
                    .unwrap()[0]
            })
            .collect::<Vec<_>>();

        let mut components = Vec::new();
        for (input, r#type, axes) in [
            (values[1], component_type.clone(), vec![0, 2]),
            (values[2], component_type.clone(), vec![0, 1]),
            (values[3], component_type.with_data_type(DataType::Boolean), vec![0, 1]),
        ] {
            components.push(
                builder
                    .add_instruction(
                        ArrayIrOperation::Array(ArrayOperation::Broadcast(BroadcastOperation::new(r#type, axes))),
                        vec![],
                        vec![input],
                        None,
                    )
                    .unwrap()[0],
            );
        }

        // Fill and drop modes treat the negative sentinel as invalid, so it never wraps to the final source row.
        let rows = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Select(SelectOperation::new())),
                vec![],
                vec![components[2], components[0], sentinel],
                None,
            )
            .unwrap()[0];

        let indices = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Concatenate(
                    ConcatenateOperation::<ArrayType>::new(2, 3).unwrap(),
                )),
                vec![],
                vec![rows, components[1]],
                None,
            )
            .unwrap()[0];

        let gathered = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Gather(
                    GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0, 1], vec![0, 1]), vec![1, 1])
                        .with_mode(GatherMode::Fill { value: Some(Box::new(Array::scalar(-7i32).unwrap())) }),
                )),
                vec![],
                vec![values[0], indices],
                None,
            )
            .unwrap()[0];

        let updates = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                vec![],
                vec![gathered, increment],
                None,
            )
            .unwrap()[0];

        let replaced = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Scatter(
                    ScatterOperation::new(
                        ScatterDimensionNumbers::new(vec![], vec![0, 1], vec![0, 1]),
                        ScatterReductionKind::Overwrite,
                    )
                    .with_mode(ScatterMode::Drop),
                )),
                vec![],
                vec![values[0], indices, updates],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                vec![],
                vec![inputs[0], replaced],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                vec![],
                vec![inputs[4], gathered],
                None,
            )
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap();
        KernelDefinition::new(call, body).unwrap()
    }

    #[test]
    fn test_tile_load_window_error() {
        let type_error = TileLoadWindowError::from(TypeError::invalid("invalid tile signature"));
        assert_eq!(type_error.to_string(), "invalid tile signature");
        assert_eq!(type_error.clone(), type_error);

        let unproven = TileLoadWindowError::Unproven { reason: "start bounds are unbounded" };
        assert_eq!(unproven.to_string(), "start bounds are unbounded");
        assert_ne!(type_error, unproven);

        let entries = HashMap::from([(type_error.clone(), "type"), (unproven.clone(), "unproven")]);
        assert_eq!(entries.get(&type_error), Some(&"type"));
        assert_eq!(entries.get(&unproven), Some(&"unproven"));
    }

    #[test]
    fn test_tile_load_operation_new() {
        let operation = TileLoadOperation::new(vec![2, 3], BoundaryPolicy::Masked).unwrap();
        assert_eq!(operation.name(), TILE_LOAD_OPERATION_NAME);
        assert_eq!(operation.block_shape(), &[2, 3]);
        assert_eq!(operation.boundary_policy(), BoundaryPolicy::Masked);
        assert!(operation.transforms().is_empty());
        assert!(operation.requires_runtime_assertion());
        assert_eq!(
            operation.to_string(),
            "tile_load [block_shape=[2, 3], boundary=Masked, requires_runtime_assertion=true]",
        );
        assert_eq!(
            TileLoadOperation::new(vec![MAX_DIMENSION_EXTENT + 1], BoundaryPolicy::Masked),
            Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))),
        );
    }

    #[test]
    fn test_tile_load_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation =
            TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);

        // The provided transforms replace the earlier ones.
        assert!(operation.with_transforms(vec![]).transforms().is_empty());
    }

    #[test]
    fn test_tile_load_operation_with_input_types() {
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let start = |upper: Option<usize>| {
            ArrayIrType::Dimension(DimensionType::new("start", DimensionBounds::non_negative(upper).unwrap()))
        };
        let refine = |boundary: BoundaryPolicy, start: ArrayIrType| {
            TileLoadOperation::new(vec![2], boundary)
                .unwrap()
                .with_input_types(&[source.clone(), start, padding.clone()])
                .map(|operation| operation.requires_runtime_assertion())
        };

        // The largest start plus the tile extent must fit the canonical dimension width, and an in-bounds window must
        // also fit the source view.
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(3))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(MAX_DIMENSION_EXTENT - 1))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(MAX_DIMENSION_EXTENT))), Ok(true));
        assert_eq!(refine(BoundaryPolicy::Masked, start(None)), Ok(true));
        assert_eq!(refine(BoundaryPolicy::InBounds, start(Some(3))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::InBounds, start(Some(4))), Ok(true));
        assert_eq!(
            refine(BoundaryPolicy::Masked, padding.clone()),
            Err(TypeError::invalid(format!("`{TILE_LOAD_OPERATION_NAME}` starts must be canonical dimensions"))),
        );

        // An operation without the check rejects input types that require it rather than silently dropping its effect.
        let proved = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked)
            .unwrap()
            .with_input_types(&[source.clone(), start(Some(3)), padding.clone()])
            .unwrap();

        assert_eq!(
            proved.infer_output_types(&[source.clone(), start(None), padding.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            ))),
        );

        // Refining it again recomputes the requirement for the new input types, which restores the check.
        assert_eq!(
            proved
                .with_input_types(&[source, start(None), padding])
                .map(|operation| operation.requires_runtime_assertion()),
            Ok(true),
        );
    }

    #[test]
    fn test_tile_load_operation_validate_total_windows() {
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let inputs = |upper| {
            [
                source.clone(),
                ArrayIrType::Dimension(DimensionType::new("start", DimensionBounds::non_negative(upper).unwrap())),
                padding.clone(),
            ]
        };

        let in_bounds = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        let masked = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(in_bounds.validate_total_windows(&inputs(Some(3))), Ok(()));
        assert_eq!(masked.validate_total_windows(&inputs(Some(4))), Ok(()));

        // A proof from an earlier signature does not carry over to wider start bounds.
        let in_bounds = in_bounds.with_input_types(&inputs(Some(3))).unwrap();
        assert_eq!(
            in_bounds.validate_total_windows(&inputs(Some(4))),
            Err(TileLoadWindowError::Unproven {
                reason: "in-bounds tile loads require start bounds that prove the window lies inside the source view",
            }),
        );
        assert_eq!(
            masked.validate_total_windows(&inputs(None)),
            Err(TileLoadWindowError::Unproven {
                reason: "tile load start bounds must prove that the window limit fits the canonical dimension width",
            }),
        );

        assert_eq!(
            masked.validate_total_windows(&inputs(None)[..2]),
            Err(TileLoadWindowError::Type(TypeError::invalid("expected 3 inputs but got 2"))),
        );
    }

    #[test]
    fn test_tile_load_operation_type_inference() {
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));
        let host_padding =
            ArrayIrType::Array(ArrayType::scalar(DataType::F32).with_memory(Memory::Host { pinned: false }));

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
            cases = [
                {
                    input_types = [source.clone(), start.clone(), padding.clone()],
                    output_types = [ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]))],
                },
                {
                    input_types = [source.clone(), start.clone()],
                    error = "expected 3 inputs but got 2",
                },
                {
                    input_types = [padding.clone(), start.clone(), padding.clone()],
                    error = format!("`{TILE_LOAD_OPERATION_NAME}` first input must be an array reference"),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [3, 1]))),
                        start.clone(),
                        padding.clone(),
                    ],
                    error = format!("`{TILE_LOAD_OPERATION_NAME}` source requires a static shape with the block rank"),
                },
                {
                    input_types = [source.clone(), index, padding.clone()],
                    error = format!("`{TILE_LOAD_OPERATION_NAME}` starts must be canonical dimensions"),
                },
                {
                    input_types = [source.clone(), start.clone(), start.clone()],
                    error = format!("`{TILE_LOAD_OPERATION_NAME}` padding value must be a scalar array"),
                },
                {
                    input_types = [
                        source.clone(),
                        start.clone(),
                        ArrayIrType::Array(ArrayType::new_static(DataType::F32, [1])),
                    ],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` padding value must be a scalar array but got `f32[1]`",
                    ),
                },
                {
                    input_types = [source.clone(), start.clone(), ArrayIrType::Array(ArrayType::scalar(DataType::I32))],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source data type `f32` does not match padding value data type \
                         `i32`",
                    ),
                },
                {
                    input_types = [source, start.clone(), host_padding],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source and padding value must share one memory space but reside \
                         in `Device` and `Host[Unpinned]`",
                    ),
                },
            ],
        );

        // The source elements must have a physical data type.
        for data_type in [DataType::Token, DataType::Zero] {
            let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(data_type, [2])));
            let padding = ArrayIrType::Array(ArrayType::scalar(data_type));

            check_operation_type_inference!(
                operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
                cases = [{
                    input_types = [source, start.clone(), padding],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source element data type `{data_type}` must be physical",
                    ),
                }],
            );
        }
    }

    #[test]
    fn test_tile_load_operation_type_inference_transforms() {
        // The transforms select the source view before the tile window, and the result is dense.
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap().with_transforms(vec![
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ]),
            cases = [
                {
                    input_types = [source.clone(), start.clone(), padding.clone(), index],
                    output_types = [ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]))],
                },
                {
                    input_types = [source, start, padding],
                    error = "expected 4 inputs but got 3",
                },
            ],
        );
    }

    #[test]
    fn test_tile_load_operation_type_inference_sharding() {
        let start = ArrayIrType::Dimension(DimensionValue::constant(0).unwrap().r#type().into_owned());
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()]).unwrap();

        // Rank-0 and zero-extent tiles still validate padding-value sharding, reduction state, and manual variation.
        let scalar_source = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let sharded_scalar_type =
            ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap();
        let varying_scalar_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["m"]).unwrap())
            .unwrap();
        let unreduced_scalar_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        let sharded_padding = ArrayIrType::Array(sharded_scalar_type.clone());
        let varying_padding = ArrayIrType::Array(varying_scalar_type.clone());
        let unreduced_padding = ArrayIrType::Array(unreduced_scalar_type.clone());

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![], BoundaryPolicy::Masked).unwrap(),
            cases = [
                {
                    input_types = [scalar_source.clone(), sharded_padding.clone()],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` padding value type `{sharded_scalar_type}` cannot be sharded \
                         when source type `f32[]` is unsharded",
                    ),
                },
                {
                    input_types = [scalar_source.clone(), varying_padding.clone()],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching varying manual axes \
                         but got source type `f32[]` and padding value type `{varying_scalar_type}`",
                    ),
                },
                {
                    input_types = [scalar_source, unreduced_padding.clone()],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching reduced and \
                         unreduced mesh axes but got source type `f32[]` and padding value type \
                         `{unreduced_scalar_type}`",
                    ),
                },
            ],
        );

        let zero_source = ArrayType::new_static(DataType::F32, [0])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let other_mesh_padding = ArrayIrType::Array(
            ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(other_mesh, 0)).unwrap(),
        );

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![0], BoundaryPolicy::Masked).unwrap(),
            cases = [
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(zero_source.clone())),
                        start.clone(),
                        other_mesh_padding,
                    ],
                    error = format!("`{TILE_LOAD_OPERATION_NAME}` source and padding value must use the same mesh"),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(zero_source.clone())),
                        start.clone(),
                        varying_padding,
                    ],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching varying manual axes \
                         but got source type `{zero_source}` and padding value type `{varying_scalar_type}`",
                    ),
                },
            ],
        );

        // Masked tile loads reject non-empty axes sharded over explicit mesh axes larger than one, whereas in-bounds
        // tile loads accept block sizes that those mesh axes divide and tiles that cover their whole axis.
        let explicit_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_source = ArrayIrType::Reference(ReferenceType::new(
            ArrayType::new_static(DataType::F32, [4]).with_sharding(explicit_sharding.clone()).unwrap(),
        ));

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
            cases = [{
                input_types = [explicit_source.clone(), start.clone(), sharded_padding.clone()],
                error = format!(
                    "`{TILE_LOAD_OPERATION_NAME}` with masked boundary policy cannot shard non-empty tile axis 0 over \
                     explicit mesh axes of size 2",
                ),
            }],
        );

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![0], BoundaryPolicy::Masked).unwrap(),
            cases = [{
                input_types = [explicit_source.clone(), start.clone(), sharded_padding.clone()],
                output_types = [ArrayIrType::Array(
                    ArrayType::new_static(DataType::F32, [0]).with_sharding(explicit_sharding.clone()).unwrap(),
                )],
            }],
        );

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
            cases = [{
                input_types = [explicit_source.clone(), start.clone(), sharded_padding.clone()],
                output_types = [ArrayIrType::Array(
                    ArrayType::new_static(DataType::F32, [2]).with_sharding(explicit_sharding.clone()).unwrap(),
                )],
            }],
        );

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![3], BoundaryPolicy::InBounds).unwrap(),
            cases = [
                {
                    input_types = [explicit_source, start.clone(), sharded_padding.clone()],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` on a dimension sharded over explicit mesh axes requires the \
                         block size (3) at axis 0 to be divisible by the mesh-axis product (2)",
                    ),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(
                            ArrayType::new_static(DataType::F32, [3]).with_sharding(explicit_sharding.clone()).unwrap(),
                        )),
                        start.clone(),
                        sharded_padding,
                    ],
                    output_types = [ArrayIrType::Array(
                        ArrayType::new_static(DataType::F32, [3]).with_sharding(explicit_sharding).unwrap(),
                    )],
                },
            ],
        );

        // The source and the padding value must have one unreduced kind. A kind other than sum is accepted under
        // `InBounds`, where no result element is padding, and rejected under `Masked`, where the padding value fills
        // the result elements beyond the source.
        let max_sharding = Sharding::replicated(mesh.clone(), 1)
            .with_unreduced_axes(["x"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();
        let max_scalar_sharding = Sharding::replicated(mesh, 0)
            .with_unreduced_axes(["x"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();

        let max_source = ArrayIrType::Reference(ReferenceType::new(
            ArrayType::new_static(DataType::F32, [4]).with_sharding(max_sharding.clone()).unwrap(),
        ));
        let max_padding =
            ArrayIrType::Array(ArrayType::scalar(DataType::F32).with_sharding(max_scalar_sharding).unwrap());

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
            cases = [
                {
                    input_types = [max_source.clone(), start.clone(), max_padding.clone()],
                    output_types = [ArrayIrType::Array(
                        ArrayType::new_static(DataType::F32, [2]).with_sharding(max_sharding).unwrap(),
                    )],
                },
                {
                    input_types = [max_source.clone(), start.clone(), unreduced_padding],
                    error = format!(
                        "`{TILE_LOAD_OPERATION_NAME}` source and padding value must have matching unreduced kinds but \
                         got `max` and `sum`",
                    ),
                },
            ],
        );

        check_operation_type_inference!(
            operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
            cases = [{
                input_types = [max_source, start, max_padding],
                error = format!(
                    "`{TILE_LOAD_OPERATION_NAME}` with masked boundary policy does not support `max`-unreduced inputs, \
                     so reduce them before loading",
                ),
            }],
        );
    }

    #[test]
    fn test_tile_load_operation_effects() {
        let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            operation.effects().as_ref(),
            &Effects::new(
                EffectClasses::single(EffectClass::OrderedAssertion),
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
            )
            .unwrap(),
        );

        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        assert_eq!(
            operation.with_input_types(&[source, start, padding]).unwrap().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_tile_load_operation_effects_of_failing_windows() {
        /// Builds a kernel without a grid that loads one tile of extent 1 of its `f32[4]` input under `boundary` at the
        /// constant start `start` and writes that tile to its output. When `refined` is set, the tile load is refined
        /// with [`TileLoadOperation::with_input_types`], and otherwise it keeps its conservative window check.
        fn definition(boundary: BoundaryPolicy, start: usize, refined: bool) -> KernelDefinition {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(
                        ArrayType::new_static(DataType::F32, [4]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                    KernelParameter::whole_array(
                        ArrayType::new_static(DataType::F32, [1]),
                        KernelParameterAccess::WriteOnly,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();

            let input_types = call.body_input_types();
            let start = DimensionValue::constant(start).unwrap();
            let mut operation = TileLoadOperation::new(vec![1], boundary).unwrap();
            if refined {
                operation = operation
                    .with_input_types(&[
                        input_types[0].clone(),
                        ArrayIrType::Dimension(start.r#type().into_owned()),
                        ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                    ])
                    .unwrap();
            }

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let start = builder.add_constant(ArrayIrValue::Dimension(start));
            let padding = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let tile = builder.add_instruction(operation, vec![], vec![inputs[0], start, padding], None).unwrap()[0];
            builder
                .add_instruction(
                    ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                    vec![],
                    vec![inputs[1], tile],
                    None,
                )
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
        }

        // An in-bounds window at offset 4 of an `f32[4]` source and a masked window whose limit exceeds the canonical
        // dimension width both fail on the host, so the kernel that contains them must declare an ordered assertion.
        // Refinement keeps the check, because the start types do not prove these windows valid.
        let source = Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap();
        for refined in [false, true] {
            let in_bounds = definition(BoundaryPolicy::InBounds, 4, refined);
            assert_eq!(
                in_bounds.interpret(vec![source.clone()], 1),
                Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 4, limit: 5, extent: 4 })),
            );
            assert!(in_bounds.effects().classes().contains(EffectClass::OrderedAssertion));

            let masked = definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT, refined);
            assert_eq!(
                masked.interpret(vec![source.clone()], 1),
                Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                    axis: 0,
                    start: MAX_DIMENSION_EXTENT,
                    block_extent: 1,
                })),
            );
            assert!(masked.effects().classes().contains(EffectClass::OrderedAssertion));
        }

        // A refined in-bounds window at the last valid offset is proved valid and keeps the kernel free of assertions.
        let safe = definition(BoundaryPolicy::InBounds, 3, true);
        assert_eq!(safe.interpret(vec![source], 1), Ok(vec![Array::vector(vec![4f32]).unwrap()]));
        assert!(!safe.effects().classes().contains(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_tile_load_operation_render() {
        // Only an operation that retains its window check renders the flag.
        let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            operation.to_string(),
            "tile_load [block_shape=[2], boundary=Masked, requires_runtime_assertion=true]",
        );

        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let operation = operation.with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(1),
        }]);

        assert_eq!(
            operation.clone().with_input_types(&[source, start, padding]).unwrap().to_string(),
            "tile_load [block_shape=[2], boundary=Masked, transforms=[index(axis=0, index=1)]]",
        );

        // Long metadata wraps one field per line.
        let operation = operation.with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] },
        ]);

        assert_eq!(
            operation.to_string(),
            indoc! {"
                tile_load [
                    block_shape=[2],
                    boundary=Masked,
                    transforms=[index(axis=0, index=dynamic), slice(axes=[1:4])],
                    requires_runtime_assertion=true,
                ]"},
        );
    }

    #[test]
    fn test_tile_load_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation =
            TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap().with_transforms(transforms.clone());
        assert_eq!(operation.base_input_count(), 3);
        assert_eq!(operation.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(&transforms, 3..4)));
        assert_eq!(operation.reference_access_descriptor(1), None);
    }

    #[test]
    fn test_tile_load_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            operation.with_reference_access_transforms(0, transforms.clone()),
            Ok(operation.clone().with_transforms(transforms)),
        );
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{TILE_LOAD_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_tile_load_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let source = ArrayReference::new(
            Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1i32, 2, 3, 4, 5, 6]).unwrap(),
        );
        let inputs = vec![
            ArrayIrValue::Reference(source.clone()),
            ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Array(Array::scalar(-1i32).unwrap()),
        ];

        assert_eq!(
            context.bind(TileLoadOperation::new(vec![2, 2], BoundaryPolicy::Masked).unwrap(), vec![], &inputs),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2]), &[6i32, -1, -1, -1]).unwrap(),
            )]),
        );
        assert_eq!(
            context.bind(TileLoadOperation::new(vec![1, 1], BoundaryPolicy::InBounds).unwrap(), vec![], &inputs),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [1, 1]), &[6i32]).unwrap(),
            )]),
        );
        assert_eq!(
            context.bind(TileLoadOperation::new(vec![2, 2], BoundaryPolicy::InBounds).unwrap(), vec![], &inputs),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 1, limit: 3, extent: 2 })),
        );
        assert_eq!(source.read().unwrap().elements::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn test_tile_load_operation_interpretation_transforms() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let source = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let operation = TileLoadOperation::new(vec![3], BoundaryPolicy::Masked).unwrap().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
        ]);

        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(source),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(Array::scalar(-7i32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(1i64).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![5i32, 6, -7]).unwrap())]),
        );
    }

    #[test]
    fn test_tile_load_operation_interpretation_rejects_oversized_view_extents() {
        // The empty first axis gives the second axis an extent beyond the canonical dimension width without any element
        // to allocate.
        let extent = MAX_DIMENSION_EXTENT + 1;
        let source =
            ArrayReference::new(Array::new(ArrayType::new_static(DataType::I32, [0, extent]), vec![]).unwrap());
        let start = ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap());
        let inputs =
            [ArrayIrValue::Reference(source), start.clone(), start, ArrayIrValue::Array(Array::scalar(0i32).unwrap())];

        let operation = TileLoadOperation::new(vec![0, 1], BoundaryPolicy::Masked)
            .unwrap()
            .with_input_types(&inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>())
            .unwrap();
        assert!(operation.requires_runtime_assertion());

        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        assert_eq!(
            context.bind(operation, vec![], &inputs),
            Err(ProgramError::custom(BlockMappingError::InvalidArrayExtent {
                axis: 1,
                source: DimensionError::ExtentExceedsBackendWidth { value: extent, maximum: MAX_DIMENSION_EXTENT },
            })),
        );
    }

    #[test]
    fn test_tile_load_operation_interpretation_sharding_and_layouts() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let varying_scalar = Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["m"]).unwrap();
        let varying_vector = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();

        // The result keeps the manual variation of the selected source view.
        let source = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let padding = Array::from_elements(
            ArrayType::scalar(DataType::I32).with_sharding(varying_scalar.clone()).unwrap(),
            &[-9i32],
        )
        .unwrap();
        let index =
            Array::from_elements(ArrayType::scalar(DataType::I64).with_sharding(varying_scalar).unwrap(), &[1i64])
                .unwrap();
        let operation = TileLoadOperation::new(vec![3], BoundaryPolicy::Masked).unwrap().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
        ]);

        let outputs = context
            .bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(source),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(padding),
                    ArrayIrValue::Array(index),
                ],
            )
            .unwrap();

        assert_eq!(
            outputs,
            vec![ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new_static(DataType::I32, [3]).with_sharding(varying_vector).unwrap(),
                    &[5i32, 6, -9],
                )
                .unwrap(),
            )],
        );

        // A load of the complete window of a source with a strided layout returns a dense array with the same
        // logical elements.
        let strided_type =
            ArrayType::new_static(DataType::I32, [2, 2]).with_layout(Layout::Strided(StridedLayout::new(vec![4, 8])));
        let strided_source = ArrayReference::new(Array::from_elements(strided_type, &[1i32, 2, 3, 4]).unwrap());
        let dense_outputs = context
            .bind(
                TileLoadOperation::new(vec![2, 2], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    ArrayIrValue::Reference(strided_source),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
                ],
            )
            .unwrap();

        assert_eq!(dense_outputs, vec![ArrayIrValue::Array(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap())]);

        // An in-bounds load keeps an unreduced kind that is not sum.
        let max_vector = Sharding::replicated(mesh.clone(), 1)
            .with_unreduced_axes(["x"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();
        let max_scalar = Sharding::replicated(mesh, 0)
            .with_unreduced_axes(["x"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();

        let max_source = ArrayReference::new(
            Array::from_elements(
                ArrayType::new_static(DataType::I32, [3]).with_sharding(max_vector.clone()).unwrap(),
                &[3i32, 7, 9],
            )
            .unwrap(),
        );
        let max_padding =
            Array::from_elements(ArrayType::scalar(DataType::I32).with_sharding(max_scalar).unwrap(), &[0i32]).unwrap();
        let max_outputs = context
            .bind(
                TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    ArrayIrValue::Reference(max_source),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(max_padding),
                ],
            )
            .unwrap();

        assert_eq!(
            max_outputs,
            vec![ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new_static(DataType::I32, [2]).with_sharding(max_vector).unwrap(),
                    &[7i32, 9],
                )
                .unwrap(),
            )],
        );
    }

    #[test]
    fn test_tile_load_operation_interpretation_empty_windows() {
        // A masked window that the source clips to nothing fills the tile with the exact encoding of the padding value,
        // here a NaN with a payload, and a tile without elements stays empty.
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let padding = Array::scalar(f32::from_bits(0x7fc01234)).unwrap();
        let inputs = vec![
            ArrayIrValue::Reference(ArrayReference::new(Array::vector(Vec::<f32>::new()).unwrap())),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
            ArrayIrValue::Array(padding.clone()),
        ];

        let values = context
            .bind(TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(), vec![], &inputs)
            .unwrap();
        let ArrayIrValue::Array(value) = &values[0] else { unreachable!() };
        assert_eq!(value.logical_bytes(), padding.logical_bytes().repeat(2));
        assert_eq!(
            context.bind(TileLoadOperation::new(vec![0], BoundaryPolicy::Masked).unwrap(), vec![], &inputs),
            Ok(vec![ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap())]),
        );
    }

    #[test]
    fn test_tile_load_operation_interpretation_overlapping_windows() {
        let source_type = ArrayType::new_static(DataType::F32, [1, 5]);
        let filter_type = ArrayType::new_static(DataType::F32, [3, 1]);
        let output_type = ArrayType::new_static(DataType::F32, [3, 1]);
        let operation = KernelCallOperation::from_tiled_output(
            &[source_type.clone(), filter_type.clone()],
            output_type.clone(),
            2,
            vec![1, 1],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs =
            operation.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let padding = builder.add_constant(ArrayIrValue::Array(Array::scalar(0.0f32).unwrap()));

        // Adjacent grid points read overlapping source windows while their mapped outputs remain disjoint.
        let window = builder
            .add_instruction(
                TileLoadOperation::new(vec![1, 3], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                vec![inputs[0], zero, inputs[3], padding],
                None,
            )
            .unwrap()[0];

        let filter = builder
            .add_instruction(
                ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
                vec![],
                vec![inputs[1]],
                None,
            )
            .unwrap()[0];

        let result = builder
            .add_instruction(
                ArrayIrOperation::from(ArrayOperation::Dot(DotOperation::matmul())),
                vec![],
                vec![window, filter],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                vec![],
                vec![inputs[2], result],
                None,
            )
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap();
        let definition = KernelDefinition::new(operation, body).unwrap();
        assert_eq!(
            definition.interpret(
                vec![
                    Array::from_elements(source_type, &[1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap(),
                    Array::from_elements(filter_type, &[2.0f32, -1.0, 3.0]).unwrap(),
                ],
                3,
            ),
            Ok(vec![Array::from_elements(output_type, &[9.0f32, 13.0, 17.0]).unwrap()]),
        );
    }

    #[test]
    fn test_tile_load_operation_serialization() {
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let valid_start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2)));
        let invalid_start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(3)));
        let padding = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        // A proved operation records that it requires no runtime assertion, and type inference rejects a decoded record
        // whose input types do not prove its windows.
        let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds)
            .unwrap()
            .with_input_types(&[source.clone(), valid_start.clone(), padding.clone()])
            .unwrap();
        let json = r#"{"block_shape":[2],"boundary_policy":"InBounds","requires_runtime_assertion":false}"#;
        assert_eq!(serde_json::to_string(&operation).unwrap(), json);

        let decoded = serde_json::from_str::<TileLoadOperation>(json).unwrap();
        assert_eq!(decoded, operation);
        assert_eq!(
            decoded.infer_output_types(&[source.clone(), invalid_start, padding.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            ))),
        );

        // The record omits the transforms, which a serialized program stores with the reference accesses of the
        // instruction.
        let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let json = r#"{"block_shape":[2],"boundary_policy":"Masked","requires_runtime_assertion":true}"#;
        assert_eq!(serde_json::to_string(&operation.clone().with_transforms(transforms)).unwrap(), json);
        assert_eq!(serde_json::from_str::<TileLoadOperation>(json).unwrap(), operation);

        // A record with a block extent that no constructor accepts decodes, and type inference rejects it.
        let json = format!(
            r#"{{"block_shape":[{}],"boundary_policy":"Masked","requires_runtime_assertion":true}}"#,
            MAX_DIMENSION_EXTENT + 1,
        );

        assert_eq!(
            serde_json::from_str::<TileLoadOperation>(&json)
                .unwrap()
                .infer_output_types(&[source, valid_start, padding], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))),
        );
    }

    #[test]
    fn test_tile_store_operation_new() {
        let operation = TileStoreOperation::new(vec![2, 3], BoundaryPolicy::Masked).unwrap();
        assert_eq!(operation.name(), TILE_STORE_OPERATION_NAME);
        assert_eq!(operation.block_shape(), &[2, 3]);
        assert_eq!(operation.boundary_policy(), BoundaryPolicy::Masked);
        assert!(operation.transforms().is_empty());
        assert!(operation.requires_runtime_assertion());
        assert_eq!(
            operation.to_string(),
            "tile_store [block_shape=[2, 3], boundary=Masked, requires_runtime_assertion=true]",
        );
        assert_eq!(
            TileStoreOperation::new(vec![MAX_DIMENSION_EXTENT + 1], BoundaryPolicy::InBounds),
            Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))),
        );
    }

    #[test]
    fn test_tile_store_operation_with_atomic_add() {
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert!(!store.is_atomic());

        let atomic = store.with_atomic_add();
        assert!(atomic.is_atomic());
        assert!(!atomic.is_reduction());
        assert_eq!(
            atomic.effects().as_ref(),
            &Effects::new(
                EffectClasses::single(EffectClass::OrderedAssertion),
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::AtomicAccumulate }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_tile_store_operation_with_reduce_sum() {
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let reduction = store.clone().with_reduce_sum();
        assert!(reduction.is_atomic());
        assert!(reduction.is_reduction());
        assert_eq!(reduction.effects(), store.with_atomic_add().effects());
    }

    #[test]
    fn test_tile_store_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds)
            .unwrap()
            .with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);

        // The provided transforms replace the earlier ones.
        assert!(operation.with_transforms(vec![]).transforms().is_empty());
    }

    #[test]
    fn test_tile_store_operation_with_input_types() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let start = |upper: Option<usize>| {
            ArrayIrType::Dimension(DimensionType::new("start", DimensionBounds::non_negative(upper).unwrap()))
        };
        let refine = |boundary: BoundaryPolicy, start: ArrayIrType| {
            TileStoreOperation::new(vec![2], boundary)
                .unwrap()
                .with_input_types(&[destination.clone(), start, tile.clone()])
                .map(|operation| operation.requires_runtime_assertion())
        };

        // The largest start plus the tile extent must fit the canonical dimension width, and an in-bounds window must
        // also fit the destination view.
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(4))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(MAX_DIMENSION_EXTENT - 1))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::Masked, start(Some(MAX_DIMENSION_EXTENT))), Ok(true));
        assert_eq!(refine(BoundaryPolicy::Masked, start(None)), Ok(true));
        assert_eq!(refine(BoundaryPolicy::InBounds, start(Some(3))), Ok(false));
        assert_eq!(refine(BoundaryPolicy::InBounds, start(Some(4))), Ok(true));
        assert_eq!(
            refine(BoundaryPolicy::Masked, tile.clone()),
            Err(TypeError::invalid(format!("`{TILE_STORE_OPERATION_NAME}` starts must be canonical dimensions"))),
        );

        // An operation without the check rejects input types that require it rather than silently dropping its effect.
        let proved = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds)
            .unwrap()
            .with_input_types(&[destination.clone(), start(Some(3)), tile.clone()])
            .unwrap();

        assert_eq!(
            proved.infer_output_types(&[destination.clone(), start(Some(4)), tile.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            ))),
        );

        // Refining it again recomputes the requirement for the new input types, which restores the check.
        assert_eq!(
            proved
                .with_input_types(&[destination, start(Some(4)), tile])
                .map(|operation| operation.requires_runtime_assertion()),
            Ok(true),
        );
    }

    #[test]
    fn test_tile_store_operation_validate_total_windows() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let start = |upper: Option<usize>| {
            ArrayIrType::Dimension(DimensionType::new("start", DimensionBounds::non_negative(upper).unwrap()))
        };

        let in_bounds = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(in_bounds.validate_total_windows(&[destination.clone(), start(Some(3)), tile.clone()]), Ok(()));
        assert_eq!(
            in_bounds.validate_total_windows(&[destination.clone(), start(Some(4)), tile.clone()]),
            Err(TileLoadWindowError::Unproven {
                reason: "in-bounds tile stores require start bounds that prove the window lies inside the destination \
                         view",
            }),
        );

        let masked = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(masked.validate_total_windows(&[destination.clone(), start(Some(8)), tile.clone()]), Ok(()));
        assert_eq!(
            masked.validate_total_windows(&[destination, start(None), tile]),
            Err(TileLoadWindowError::Unproven {
                reason: "tile store start bounds must prove that the window limit fits the canonical dimension width",
            }),
        );
        assert_eq!(
            masked.validate_total_windows(&[]),
            Err(TileLoadWindowError::Type(TypeError::invalid("expected 3 inputs but got 0"))),
        );
    }

    #[test]
    fn test_tile_store_operation_type_inference() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4, 5])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 3]));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));
        let host_tile = ArrayIrType::Array(
            ArrayType::new_static(DataType::F32, [2, 3]).with_memory(Memory::Host { pinned: false }),
        );

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2, 3], BoundaryPolicy::Masked).unwrap(),
            cases = [
                {
                    input_types = [destination.clone(), start.clone(), start.clone(), tile.clone()],
                    output_types = [],
                },
                {
                    input_types = [destination.clone(), tile.clone()],
                    error = "expected 4 inputs but got 2",
                },
                {
                    input_types = [tile.clone(), start.clone(), start.clone(), tile.clone()],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` first input must be an array reference"),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4]))),
                        start.clone(),
                        start.clone(),
                        tile.clone(),
                    ],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination requires a static shape with the block rank",
                    ),
                },
                {
                    input_types = [destination.clone(), index, start.clone(), tile.clone()],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` starts must be canonical dimensions"),
                },
                {
                    input_types = [destination.clone(), start.clone(), start.clone(), start.clone()],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` tile value must be an array"),
                },
                {
                    input_types = [
                        destination.clone(),
                        start.clone(),
                        start.clone(),
                        ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 2])),
                    ],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` tile value shape `[2, 2]` must match block shape `[2, 3]`",
                    ),
                },
                {
                    input_types = [
                        destination.clone(),
                        start.clone(),
                        start.clone(),
                        ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2, 3])),
                    ],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination data type `f32` does not match tile value data \
                         type `i32`",
                    ),
                },
                {
                    input_types = [destination, start.clone(), start.clone(), host_tile],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination and tile value must share one memory space but \
                         reside in `Device` and `Host[Unpinned]`",
                    ),
                },
            ],
        );

        // The destination elements must have a physical data type.
        for data_type in [DataType::Token, DataType::Zero] {
            let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(data_type, [4, 5])));
            let tile = ArrayIrType::Array(ArrayType::new_static(data_type, [2, 3]));

            check_operation_type_inference!(
                operation = TileStoreOperation::new(vec![2, 3], BoundaryPolicy::Masked).unwrap(),
                cases = [{
                    input_types = [destination, start.clone(), start.clone(), tile],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination element data type `{data_type}` must be physical",
                    ),
                }],
            );
        }
    }

    #[test]
    fn test_tile_store_operation_type_inference_atomic_add() {
        let start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(0)));
        let boolean = ArrayType::new_static(DataType::Boolean, [2]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("u", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1).with_unreduced_axes(["u"]).unwrap();
        let tile = ArrayType::new_static(DataType::F32, [2]);
        let sum = tile.clone().with_sharding(sharding.clone()).unwrap();
        let max = tile.with_sharding(sharding.with_unreduced_kind(UnreducedKind::Max).unwrap()).unwrap();

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap().with_atomic_add(),
            cases = [
                {
                    input_types = [ReferenceType::new(sum.clone()).into(), start.clone(), sum.into()],
                    output_types = [],
                },
                {
                    input_types = [ReferenceType::new(boolean.clone()).into(), start.clone(), boolean.into()],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` does not support input data type `bool`"),
                },
                {
                    input_types = [ReferenceType::new(max.clone()).into(), start, max.into()],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` supports only unreduced inputs of kind `sum` but got kind `max`",
                    ),
                },
            ],
        );
    }

    #[test]
    fn test_tile_store_operation_type_inference_reduce_sum() {
        let integer = ArrayType::scalar(DataType::I32);
        let float = ArrayType::scalar(DataType::F32);

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![], BoundaryPolicy::Masked).unwrap().with_reduce_sum(),
            cases = [
                {
                    input_types = [ReferenceType::new(float.clone()).into(), float.into()],
                    output_types = [],
                },
                {
                    input_types = [ReferenceType::new(integer.clone()).into(), integer.into()],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` additive reductions require an F32 destination"),
                },
            ],
        );
    }

    #[test]
    fn test_tile_store_operation_type_inference_transforms() {
        // The transforms select the destination view before the tile window.
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap().with_transforms(vec![
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ]),
            cases = [
                {
                    input_types = [destination.clone(), start.clone(), tile.clone(), index],
                    output_types = [],
                },
                {
                    input_types = [destination, start, tile],
                    error = "expected 4 inputs but got 3",
                },
            ],
        );
    }

    #[test]
    fn test_tile_store_operation_type_inference_sharding() {
        let start = ArrayIrType::Dimension(DimensionValue::constant(0).unwrap().r#type().into_owned());
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["m"]).unwrap();
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let max_unreduced = unreduced.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        let explicit = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let destination_type = ArrayType::new_static(DataType::F32, [4]);
        let tile_type = ArrayType::new_static(DataType::F32, [2]);
        let destination = |sharding: Option<&Sharding>| {
            ArrayIrType::Reference(ReferenceType::new(
                destination_type.clone().with_sharding(sharding.cloned()).unwrap(),
            ))
        };
        let tile = |sharding: Option<&Sharding>| {
            ArrayIrType::Array(tile_type.clone().with_sharding(sharding.cloned()).unwrap())
        };

        // The tile value has the mesh, the reduction state, and the dimension shardings of the destination view, and
        // its manual variation is any subset of that of the destination view.
        let replicated_destination_type = destination_type.clone().with_sharding(replicated.clone()).unwrap();
        let max_destination_type = destination_type.clone().with_sharding(max_unreduced.clone()).unwrap();
        let explicit_destination_type = destination_type.clone().with_sharding(explicit.clone()).unwrap();
        let replicated_tile_type = tile_type.clone().with_sharding(replicated.clone()).unwrap();
        let varying_tile_type = tile_type.clone().with_sharding(varying.clone()).unwrap();
        let unreduced_tile_type = tile_type.clone().with_sharding(unreduced.clone()).unwrap();

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
            cases = [
                {
                    input_types = [destination(Some(&replicated)), start.clone(), tile(Some(&replicated))],
                    output_types = [],
                },
                {
                    input_types = [destination(Some(&varying)), start.clone(), tile(Some(&varying))],
                    output_types = [],
                },
                {
                    input_types = [destination(Some(&varying)), start.clone(), tile(Some(&replicated))],
                    output_types = [],
                },
                {
                    input_types = [destination(Some(&max_unreduced)), start.clone(), tile(Some(&max_unreduced))],
                    output_types = [],
                },
                {
                    input_types = [
                        destination(Some(&replicated)),
                        start.clone(),
                        tile(Some(&Sharding::replicated(other_mesh, 1))),
                    ],
                    error = format!("`{TILE_STORE_OPERATION_NAME}` destination and tile value must use the same mesh"),
                },
                {
                    input_types = [destination(None), start.clone(), tile(Some(&unreduced))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching reduced and \
                         unreduced mesh axes but got destination type `{destination_type}` and tile value type \
                         `{unreduced_tile_type}`",
                    ),
                },
                {
                    input_types = [destination(Some(&max_unreduced)), start.clone(), tile(Some(&unreduced))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching unreduced kinds \
                         but got `max` and `sum`",
                    ),
                },
                {
                    input_types = [destination(Some(&replicated)), start.clone(), tile(Some(&varying))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` tile value type `{varying_tile_type}` varies over manual axis \
                         `m` that destination type `{replicated_destination_type}` does not vary over",
                    ),
                },
                {
                    input_types = [destination(None), start.clone(), tile(Some(&replicated))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` tile value type `{replicated_tile_type}` cannot be sharded \
                         when destination type `{destination_type}` is unsharded",
                    ),
                },
                {
                    input_types = [destination(Some(&explicit)), start.clone(), tile(Some(&replicated))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching dimension \
                         shardings but got destination type `{explicit_destination_type}` and tile value type \
                         `{replicated_tile_type}`",
                    ),
                },
                {
                    input_types = [destination(Some(&max_unreduced)), start.clone(), tile(Some(&replicated))],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` destination and tile value must have matching reduced and \
                         unreduced mesh axes but got destination type `{max_destination_type}` and tile value type \
                         `{replicated_tile_type}`",
                    ),
                },
            ],
        );

        // Masked tile stores reject non-empty axes sharded over explicit mesh axes larger than one, whereas in-bounds
        // tile stores accept block sizes that those mesh axes divide and tiles that cover their whole axis.
        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
            cases = [{
                input_types = [destination(Some(&explicit)), start.clone(), tile(Some(&explicit))],
                error = format!(
                    "`{TILE_STORE_OPERATION_NAME}` with masked boundary policy cannot shard non-empty tile axis 0 \
                     over explicit mesh axes of size 2",
                ),
            }],
        );

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![0], BoundaryPolicy::Masked).unwrap(),
            cases = [{
                input_types = [
                    destination(Some(&explicit)),
                    start.clone(),
                    ArrayIrType::Array(
                        ArrayType::new_static(DataType::F32, [0]).with_sharding(explicit.clone()).unwrap(),
                    ),
                ],
                output_types = [],
            }],
        );

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
            cases = [{
                input_types = [destination(Some(&explicit)), start.clone(), tile(Some(&explicit))],
                output_types = [],
            }],
        );

        let wide_tile =
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3]).with_sharding(explicit.clone()).unwrap());

        check_operation_type_inference!(
            operation = TileStoreOperation::new(vec![3], BoundaryPolicy::InBounds).unwrap(),
            cases = [
                {
                    input_types = [destination(Some(&explicit)), start.clone(), wide_tile.clone()],
                    error = format!(
                        "`{TILE_STORE_OPERATION_NAME}` on a dimension sharded over explicit mesh axes requires the \
                         block size (3) at axis 0 to be divisible by the mesh-axis product (2)",
                    ),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(
                            ArrayType::new_static(DataType::F32, [3]).with_sharding(explicit).unwrap(),
                        )),
                        start,
                        wide_tile,
                    ],
                    output_types = [],
                },
            ],
        );
    }

    #[test]
    fn test_tile_store_operation_effects() {
        let checked = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(
            checked.effects().as_ref(),
            &Effects::new(
                EffectClasses::single(EffectClass::OrderedAssertion),
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write }],
            )
            .unwrap(),
        );

        let proved = checked
            .with_input_types(&[
                ReferenceType::new(ArrayType::new_static(DataType::I32, [4])).into(),
                DimensionType::from(Dimension::Static(2)).into(),
                ArrayType::new_static(DataType::I32, [2]).into(),
            ])
            .unwrap();

        assert_eq!(
            proved.effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_tile_store_operation_render() {
        // Only an operation that retains its window check renders the flag.
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            operation.to_string(),
            "tile_store [block_shape=[2], boundary=Masked, requires_runtime_assertion=true]",
        );

        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3])));
        let start = ArrayIrType::Dimension(DimensionValue::constant(1).unwrap().r#type().into_owned());
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));

        let vector = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [3])));
        let proved = operation.clone().with_input_types(&[vector, start.clone(), tile.clone()]).unwrap();
        assert_eq!(
            proved.clone().with_atomic_add().to_string(),
            "tile_store [block_shape=[2], boundary=Masked, mode=AtomicAdd]",
        );
        assert_eq!(
            proved.with_reduce_sum().to_string(),
            "tile_store [block_shape=[2], boundary=Masked, mode=ReduceSum]",
        );

        let operation = operation.with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(1),
        }]);

        assert_eq!(
            operation.clone().with_input_types(&[destination, start, tile]).unwrap().to_string(),
            "tile_store [block_shape=[2], boundary=Masked, transforms=[index(axis=0, index=1)]]",
        );

        // Long metadata wraps one field per line.
        let operation = operation.with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] },
        ]);

        assert_eq!(
            operation.to_string(),
            indoc! {"
                tile_store [
                    block_shape=[2],
                    boundary=Masked,
                    transforms=[index(axis=0, index=dynamic), slice(axes=[1:4])],
                    requires_runtime_assertion=true,
                ]"},
        );
    }

    #[test]
    fn test_tile_store_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)
            .unwrap()
            .with_transforms(transforms.clone());
        assert_eq!(operation.base_input_count(), 3);
        assert_eq!(operation.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(&transforms, 3..4)));
        assert_eq!(operation.reference_access_descriptor(1), None);
    }

    #[test]
    fn test_tile_store_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            operation.with_reference_access_transforms(0, transforms.clone()),
            Ok(operation.clone().with_transforms(transforms)),
        );
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{TILE_STORE_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_tile_store_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        assert_eq!(
            context.bind(
                TileStoreOperation::new(vec![1, 2], BoundaryPolicy::InBounds).unwrap(),
                vec![],
                &[
                    ArrayIrValue::Reference(destination.clone()),
                    ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(Array::matrix(1, 2, vec![7i32, 8]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(destination.read(), Ok(Array::matrix(2, 3, vec![1i32, 7, 8, 4, 5, 6]).unwrap()));

        // A window beyond the destination view fails an in-bounds store, which writes nothing, whereas a masked store
        // writes the clipped prefix of the tile.
        let tile = Array::matrix(2, 2, vec![10i32, 20, 30, 40]).unwrap();
        let inputs = [
            ArrayIrValue::Reference(destination.clone()),
            ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Array(tile.clone()),
        ];

        assert_eq!(
            context.bind(TileStoreOperation::new(vec![2, 2], BoundaryPolicy::InBounds).unwrap(), vec![], &inputs),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 1, limit: 3, extent: 2 })),
        );
        assert_eq!(destination.read(), Ok(Array::matrix(2, 3, vec![1i32, 7, 8, 4, 5, 6]).unwrap()));

        let masked = TileStoreOperation::new(vec![2, 2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(context.bind(masked.clone(), vec![], &inputs), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::matrix(2, 3, vec![1i32, 7, 8, 4, 5, 10]).unwrap()));

        // A masked store whose window is empty on the first axis still checks the window limit on the second axis, and
        // it writes nothing when that check passes.
        let mut inputs = [
            ArrayIrValue::Reference(destination.clone()),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(MAX_DIMENSION_EXTENT).unwrap()),
            ArrayIrValue::Array(tile),
        ];

        assert_eq!(
            context.bind(masked.clone(), vec![], &inputs),
            Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                axis: 1,
                start: MAX_DIMENSION_EXTENT,
                block_extent: 2,
            })),
        );

        inputs[2] = ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap());
        assert_eq!(context.bind(masked, vec![], &inputs), Ok(vec![]));
        assert_eq!(destination.read(), Ok(Array::matrix(2, 3, vec![1i32, 7, 8, 4, 5, 10]).unwrap()));
    }

    #[test]
    fn test_tile_store_operation_interpretation_transforms() {
        // The transforms select the destination view before the tile window, and a destination with a strided layout
        // keeps that layout across a masked store.
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination_type =
            ArrayType::new_static(DataType::I32, [2, 2]).with_layout(Layout::Strided(StridedLayout::new(vec![4, 8])));
        let destination =
            ArrayReference::new(Array::from_elements(destination_type.clone(), &[1i32, 2, 3, 4]).unwrap());

        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
        ]);
        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(destination.clone()),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![70i32, 80]).unwrap()),
                    ArrayIrValue::Array(Array::scalar(1i32).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(destination.read(), Ok(Array::from_elements(destination_type, &[1i32, 2, 3, 70]).unwrap()));
    }

    #[test]
    fn test_tile_store_operation_serialization() {
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4])));
        let valid_start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2)));
        let invalid_start = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(3)));
        let tile = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));

        // A proved operation records that it requires no runtime assertion, and type inference rejects a decoded record
        // whose input types do not prove its windows.
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds)
            .unwrap()
            .with_input_types(&[destination.clone(), valid_start.clone(), tile.clone()])
            .unwrap();
        let json = r#"{"block_shape":[2],"boundary_policy":"InBounds","requires_runtime_assertion":false}"#;
        assert_eq!(serde_json::to_string(&operation).unwrap(), json);

        let decoded = serde_json::from_str::<TileStoreOperation>(json).unwrap();
        assert_eq!(decoded, operation);
        assert_eq!(
            decoded.infer_output_types(&[destination.clone(), invalid_start, tile.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` was constructed without a runtime window check but these input types \
                 require one",
            ))),
        );

        // The record omits the transforms, which a serialized program stores with the reference accesses of the
        // instruction.
        let operation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let json = r#"{"block_shape":[2],"boundary_policy":"Masked","requires_runtime_assertion":true}"#;
        assert_eq!(serde_json::to_string(&operation.clone().with_transforms(transforms)).unwrap(), json);
        assert_eq!(serde_json::from_str::<TileStoreOperation>(json).unwrap(), operation);

        let atomic = operation.with_atomic_add();
        let json =
            r#"{"block_shape":[2],"boundary_policy":"Masked","requires_runtime_assertion":true,"mode":"AtomicAdd"}"#;
        assert_eq!(serde_json::to_string(&atomic).unwrap(), json);
        assert_eq!(serde_json::from_str::<TileStoreOperation>(json).unwrap(), atomic);

        // A record with a block extent that no constructor accepts decodes, and type inference rejects it.
        let json = format!(
            r#"{{"block_shape":[{}],"boundary_policy":"Masked","requires_runtime_assertion":true}}"#,
            MAX_DIMENSION_EXTENT + 1,
        );

        assert_eq!(
            serde_json::from_str::<TileStoreOperation>(&json)
                .unwrap()
                .infer_output_types(&[destination, valid_start, tile], &[]),
            Err(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))),
        );
    }

    #[test]
    fn test_tile_store_operation_serialization_positional() {
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let inputs = [
            ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [4]))),
            ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2))),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2])),
        ];

        // A sequence exercises positional decoding even for the ordinary mode omitted from keyed JSON.
        for operation in [store.clone(), store.clone().with_atomic_add(), store.with_reduce_sum()] {
            let proved = operation.clone().with_input_types(&inputs).unwrap();
            for (operation, assertion) in [(operation, true), (proved, false)] {
                let record = serde_json::to_string(&([2], BoundaryPolicy::Masked, assertion, operation.mode)).unwrap();
                assert_eq!(serde_json::from_str::<TileStoreOperation>(&record).unwrap(), operation);
            }
        }
    }

    #[test]
    fn test_kernel_advanced_indexing() {
        let definition = advanced_index_definition(KernelParameterAccess::ReadWrite);
        let source = Array::matrix(3, 4, (0i32..12).collect()).unwrap();
        let rows = Array::matrix(2, 1, vec![2i32, 0]).unwrap();
        let columns = Array::matrix(1, 3, vec![3i32, 1, 0]).unwrap();
        let mask = Array::matrix(2, 3, vec![true, false, true, false, true, true]).unwrap();

        assert_eq!(
            definition.interpret(vec![source.clone(), rows, columns, mask], 1),
            Ok(vec![
                Array::matrix(3, 4, vec![100i32, 101, 2, 3, 4, 5, 6, 7, 108, 9, 10, 111]).unwrap(),
                Array::matrix(2, 3, vec![11i32, -7, 8, -7, 1, 0]).unwrap(),
            ]),
        );
        assert_eq!(source, Array::matrix(3, 4, (0i32..12).collect()).unwrap());

        // An active query with an invalid index fills and drops exactly like a masked query.
        assert_eq!(
            definition.interpret(
                vec![
                    source,
                    Array::matrix(2, 1, vec![-1i32, 0]).unwrap(),
                    Array::matrix(1, 3, vec![4i32, 1, 0]).unwrap(),
                    Array::matrix(2, 3, vec![true; 6]).unwrap(),
                ],
                1,
            ),
            Ok(vec![
                Array::matrix(3, 4, vec![100i32, 101, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]).unwrap(),
                Array::matrix(2, 3, vec![-7i32, -7, -7, -7, 1, 0]).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_kernel_advanced_indexing_requires_initialized_destination() {
        // The boundary admits a read of a write-only destination, and the initialization analysis then rejects it
        // because nothing has written the destination before the scatter reads it.
        let definition = advanced_index_definition(KernelParameterAccess::WriteOnly);
        let body = definition.body().entry_region_ref();
        assert_eq!(
            body.validate_kernel_initialization(definition.operation(), 1),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(body.id(), 0),
                root: ReferenceRoot::RegionInput { region: body.id(), input_index: 0 },
            }),
        );
    }
}
