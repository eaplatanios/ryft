use crate::arrays::{
    ArrayBatch, ArrayBatchingPolicy, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrType, ArrayType, DataType, Dimension,
    DimensionType, DimensionValue, MeshAxisType, Shape, Sharding, ShardingDimension,
};
use crate::batching::{BatchableOperation, BatchingContext, BatchingPolicy, RecursiveBatchingPolicy};
use crate::contexts::{Context, ContextProjection, ProjectedContext, StagingContext};
use crate::differentiation::{DerivativeTransform, DifferentiationError, DifferentiationParameterRole};
use crate::operations::{
    Add, Broadcast, BroadcastOperation, Compare, ComparisonDirection, Fill, Iota, Mul, One, Reshape, Select, Slice,
    Transpose, TransposeOperation, Zero,
};
use crate::parameters::ParameterPath;
use crate::programs::{
    ProgramError, ProvenanceScope, ReferenceType, RegionRef, Type, TypeError, Typed, Value, ValueProjection,
};
use crate::tracing::TracingContext;

/// A [`Type`] whose forward perturbations and reverse adjoints carry well-defined differential representations.
/// Differential values need not use the primal representation. A compact primal storage format may require a wider
/// signed type to support zero, addition, and negative linear contributions.
pub trait DifferentiableType: Type {
    /// Returns `true` if this [`Type`] represents the trivial differential space whose only possible value is zero
    /// (e.g., [`DataType::Zero`]). Generic transform code uses this property to distinguish a first-class zero-space
    /// type from a type that can carry live, potentially non-zero differential values.
    fn is_zero_space(&self) -> bool;

    /// Returns the [`Type`] that forward mode tangents of values of this [`Type`] carry. The returned type is used
    /// for forward mode inputs, outputs, structural zeros, and intermediate Jacobian-Vector Product (JVP) values. It
    /// preserves primal placement metadata because a tangent follows the same forward data flow as its primal, but
    /// not metadata about how one primal value is stored (e.g., the explicit layout of an array), because a tangent
    /// is another value that nothing requires to be stored in the same way. Most differentiable types use themselves,
    /// but specialized storage representations may use a wider differential representation. For example,
    /// [`DataType::F8E5M3FNU`] and [`DataType::F8E8M0FNU`] use [`DataType::F32`] because their unsigned formats cannot
    /// represent negative linear contributions. Non-differentiable types return a first-class zero-space type, such as
    /// [`DataType::Zero`]. Generated linear programs are compact with respect to such types (i.e., where a program
    /// boundary would carry one tangent input or output per primal leaf, leaves whose tangent type
    /// [`is_zero_space`](Self::is_zero_space) get no boundary input or output at all). Structured callable transforms
    /// such as [`Pushforward`](crate::Pushforward) still expose the complete leaf-for-leaf public derivative tree and
    /// restore each omitted leaf as a typed zero at their public boundaries. Types that cannot participate in forward
    /// differentiation return an error instead of fabricating a zero-space representation.
    fn tangent(&self) -> Result<Self, DifferentiationError>;

    /// Returns the [`Type`] that reverse mode cotangents of values of this [`Type`] carry. The returned type is the
    /// representation used for reverse mode seeds, accumulation, structural zeros, and outputs. In most cases it is the
    /// type itself, but it may instead be a distinct representation that supports the required linear operations. For
    /// example, [`DataType::F8E8M0FNU`] uses [`DataType::F32`] cotangents because its unsigned power-of-two storage
    /// format cannot represent zero or negative values, while [`ArrayType`] also swaps the unreduced and reduced axes
    /// of its [`Sharding`]. Refer to [`Sharding::cotangent`] for more information. Like a tangent type, a cotangent
    /// type keeps no metadata about how one primal value is stored (e.g., the explicit layout of an array), so a
    /// consumer that needs a derivative in a specific layout requests it at its own boundary. This mapping is not
    /// required to be
    /// an _involution_ (i.e., a specialized primal representation may map to a general-purpose cotangent representation
    /// that is itself a fixed point). Non-differentiable types return a first-class zero-space type. Reverse mode
    /// accumulates no live adjoint for values of those types, and generated linear programs are compact with respect
    /// to them (i.e., where a pullback boundary would carry one cotangent input per primal output and one cotangent
    /// output per primal input, leaves whose cotangent type [`is_zero_space`](Self::is_zero_space) get no boundary
    /// input or output at all). Structured callable transforms such as [`Pullback`](crate::Pullback) still expose the
    /// complete leaf-for-leaf public derivative tree and restore each omitted leaf as a typed zero at their public
    /// boundaries. Types that cannot participate in reverse differentiation return an error instead of fabricating a
    /// zero-space representation.
    fn cotangent(&self) -> Result<Self, DifferentiationError>;

    /// Returns whether `actual` can seed a pullback expecting this cotangent type. The seed keeps its own placement
    /// and the pullback's operations consume it on those devices. The default checks [`Type::is_interchangeable_with`].
    /// Array types require the same element type, shape, memory, manual variation, and reduction state. If either
    /// sharding is unspecified or both meshes are automatic, the shardings may differ as long as neither carries
    /// manual variation or reduction state. When both types name a mesh and either mesh has an explicit axis, their
    /// abstract shardings must agree. Physical device assignments and layouts do not affect seed compatibility.
    #[inline]
    fn accepts_cotangent_seed(&self, actual: &Self) -> bool {
        self.is_interchangeable_with(actual)
    }
}

impl DifferentiableType for DataType {
    #[inline]
    fn is_zero_space(&self) -> bool {
        *self == Self::Zero
    }

    #[inline]
    fn tangent(&self) -> Result<Self, DifferentiationError> {
        Ok(match self {
            Self::Token
            | Self::Boolean
            | Self::I1
            | Self::I2
            | Self::I4
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::U1
            | Self::U2
            | Self::U4
            | Self::U8
            | Self::U16
            | Self::U32
            | Self::U64
            | Self::Zero => Self::Zero,
            Self::F4E2M1FN
            | Self::F6E2M3FN
            | Self::F6E3M2FN
            | Self::F8E3M4
            | Self::F8E4M3
            | Self::F8E4M3FN
            | Self::F8E4M3FNUZ
            | Self::F8E4M3B11FNUZ
            | Self::F8E5M2
            | Self::F8E5M2FNUZ => *self,
            Self::F8E5M3FNU | Self::F8E8M0FNU => Self::F32,
            Self::BF16 | Self::F16 | Self::F32 | Self::F64 | Self::C64 | Self::C128 => *self,
        })
    }

    #[inline]
    fn cotangent(&self) -> Result<Self, DifferentiationError> {
        self.tangent()
    }
}

impl<T: DifferentiableType> DifferentiableType for ReferenceType<T> {
    // A reference's differential representations are references over the referent's differential representations
    // (i.e., the tangent of `ref<T>` is `ref<tangent(T)>` and the cotangent is `ref<cotangent(T)>`). Forward mode
    // differentiation threads a tangent reference beside every active primal reference and reverse mode differentiation
    // accumulates into a cotangent reference, so both keep the referent's identity-based aliasing rather than
    // snapshotting its contents.

    #[inline]
    fn is_zero_space(&self) -> bool {
        // A reference type is never zero-space, even over a zero-space referent such as `ref<zero[]>`, because a
        // reference names an allocation with persistent identity and cannot be materialized from its type alone.
        // Reporting `false` keeps a concrete boundary slot for every reference leaf, so the caller always supplies
        // the tangent reference or cotangent destination and no transform boundary ever has to produce a reference.
        false
    }

    #[inline]
    fn tangent(&self) -> Result<Self, DifferentiationError> {
        Ok(Self::new(self.referent().tangent()?))
    }

    #[inline]
    fn cotangent(&self) -> Result<Self, DifferentiationError> {
        Ok(Self::new(self.referent().cotangent()?))
    }
}

impl DifferentiableType for ArrayType {
    #[inline]
    fn is_zero_space(&self) -> bool {
        self.data_type().is_zero_space()
    }

    #[inline]
    fn tangent(&self) -> Result<Self, DifferentiationError> {
        // Forward perturbations follow their primals' placement. An explicit layout describes how one primal array
        // is stored, which its tangent does not have to share, so the tangent type has none.
        Ok(self.clone().with_data_type(self.data_type().tangent()?).with_layout(None))
    }

    #[inline]
    fn cotangent(&self) -> Result<Self, DifferentiationError> {
        // Use the element cotangent representation, clear the explicit layout (which describes how one primal array
        // is stored and which its cotangent does not have to share), swap the unreduced and reduced sharding axes,
        // and keep all other type metadata unchanged. A value that is unreduced with a kind other than a sum has no
        // cotangent. Refer to `Sharding::cotangent` for more information.
        let data_type = self.data_type().cotangent()?;
        let sharding = self
            .sharding()
            .map(Sharding::cotangent)
            .transpose()
            .map_err(|_| DifferentiationError::UndefinedCotangentType { primal_type: self.to_string() })?;
        Ok(self.clone().with_data_type(data_type).with_layout(None).with_sharding_unchecked(sharding))
    }

    fn accepts_cotangent_seed(&self, actual: &Self) -> bool {
        let declared_sharding = self.sharding();
        let actual_sharding = actual.sharding();
        if declared_sharding == actual_sharding {
            return self.is_interchangeable_with(actual);
        }

        let has_only_placement = |sharding: &Sharding| {
            sharding.varying_manual_axes().is_empty()
                && sharding.unreduced_axes().is_empty()
                && sharding.reduced_axes().is_empty()
        };

        let is_automatic =
            |sharding: &Sharding| sharding.mesh().axes().iter().all(|axis| axis.r#type() == MeshAxisType::Auto);

        // An unspecified sharding or two automatic meshes leave placement open. An explicit sharding is compared
        // when both types name a mesh. Manual variation and reduction state affect the meaning of a seed.
        (declared_sharding.is_none()
            || actual_sharding.is_none()
            || (declared_sharding.is_some_and(is_automatic) && actual_sharding.is_some_and(is_automatic)))
            && declared_sharding.is_none_or(has_only_placement)
            && actual_sharding.is_none_or(has_only_placement)
            && self
                .clone()
                .with_sharding_unchecked(None)
                .is_interchangeable_with(&actual.clone().with_sharding_unchecked(None))
    }
}

impl DifferentiableType for ArrayIrType {
    #[inline]
    fn is_zero_space(&self) -> bool {
        match self {
            Self::Array(r#type) => r#type.is_zero_space(),
            Self::Dimension(_) => true,
            Self::Reference(r#type) => r#type.is_zero_space(),
        }
    }

    #[inline]
    fn tangent(&self) -> Result<Self, DifferentiationError> {
        match self {
            Self::Array(r#type) => Ok(Self::Array(r#type.tangent()?)),
            Self::Dimension(_) => {
                // First-class dimensions describe shapes rather than numerical data. Their tangent space is
                // structurally zero and uses the ordinary `Self::Array` variant so that generic zero materialization
                // has one canonical backend representation.
                Ok(Self::Array(ArrayType::scalar(DataType::Zero)))
            }
            Self::Reference(r#type) => Ok(Self::Reference(r#type.tangent()?)),
        }
    }

    #[inline]
    fn cotangent(&self) -> Result<Self, DifferentiationError> {
        match self {
            Self::Array(r#type) => Ok(Self::Array(r#type.cotangent()?)),
            Self::Dimension(_) => {
                // As in `Self::tangent`, dimensions receive no live adjoint. Keeping the zero space in the array
                // member prevents a zero value from being mistaken for a first-class dimension.
                Ok(Self::Array(ArrayType::scalar(DataType::Zero)))
            }
            Self::Reference(r#type) => Ok(Self::Reference(r#type.cotangent()?)),
        }
    }

    #[inline]
    fn accepts_cotangent_seed(&self, actual: &Self) -> bool {
        match (self, actual) {
            (Self::Array(declared), Self::Array(actual)) => declared.accepts_cotangent_seed(actual),
            _ => self.is_interchangeable_with(actual),
        }
    }
}

/// A [`Type`] that is supported by dense differentiation functions that compute [`Jacobian`](crate::Jacobian)s and
/// [`Hessian`](crate::Hessian)s. [`Type`] and [`DifferentiableType`] describe individual primal and cotangent values,
/// but they do not state that a leaf (i.e., a [`Parameter`](crate::parameters::Parameter)) has a finite coordinate
/// space, that several directions can be represented by one value, or how packed replay results become public
/// derivative blocks. Implementations of this trait provide only those representation-specific operations. The
/// Jacobian and Hessian algorithms retain ownership of structure traversal, differentiation, ordering, and result
/// construction.
pub trait DenseDifferentiableType<C: Context<Type = Self>>: DifferentiableType {
    /// Intermediate representation of one logical [`C::Value`](crate::contexts::Domain::Value) during a packed,
    /// multi-direction derivative replay. A value is either mapped over the packed coordinate directions or replicated
    /// unchanged across them. Its logical per-direction type remains `Self`, while its physical representation may carry
    /// an additional axis that indexes those directions. [`coordinate_basis`](Self::coordinate_basis) and
    /// [`replicated`](Self::replicated) construct these values,
    /// [`replay_derivative_region`](Self::replay_derivative_region) propagates them through the derivative program,
    /// and the block extraction methods convert them back into ordinary
    /// [`C::Value`](crate::contexts::Domain::Value)s. Implementations must preserve which physical axis, if any, carries
    /// the packed directions.
    type PackedValue;

    /// Returns the dimension of the finite coordinate space represented by `r#type` (i.e., the number of independent
    /// scalar basis directions that a dense Jacobian or Hessian replay must pack for this value). This is distinct from
    /// array rank; the [`ArrayType`] implementation returns the product of all static shape extents, with dimension `1`
    /// for a scalar and `0` when any extent is zero. Returns [`DifferentiationError::NonFiniteCoordinateSpace`] when
    /// the space cannot be enumerated statically and [`DifferentiationError::CoordinateCountOverflow`] when its
    /// dimension does not fit in [`usize`].
    ///
    /// # Example
    ///
    /// An array with shape `[2, 3]` has rank `2`, but its coordinate space has dimension `6`: one independent scalar
    /// basis direction for each array element. A scalar array has rank `0` and coordinate-space dimension `1`, while
    /// an array with shape `[2, 0, 3]` has rank `3` and coordinate-space dimension `0`.
    ///
    /// # Parameters
    ///
    ///   - `r#type`: Type of the value whose coordinates will be enumerated.
    ///   - `transform`: Derivative transform requesting the coordinate space, used in diagnostics.
    ///   - `role`: Whether the parameter belongs to the transform's input or output structure.
    ///   - `path`: [`ParameterPath`] of the value within the owning
    ///     [`Parameterized`](crate::parameters::Parameterized) structure.
    fn coordinate_space_dimension(
        r#type: &Self,
        transform: DerivativeTransform,
        role: DifferentiationParameterRole,
        path: &ParameterPath,
    ) -> Result<usize, DifferentiationError>;

    /// Constructs the portion of a packed global coordinate basis that belongs to one differentiated value.
    /// If the value occupies `c` coordinates beginning at `coordinate_offset`, the returned value represents the
    /// `coordinate_count` standard-basis directions. Directions in `coordinate_offset..coordinate_offset + c` form
    /// the value's scalar identity basis, while every other direction is zero. `coordinate_type` determines which
    /// coordinates are enumerated, while `value_type` determines the differential values stored in the basis.
    ///
    /// For a value with shape `S`, this method returns a physical value with shape `[coordinate_count] ++ S`.
    /// Its element at `[k, i...]` is one exactly when `k == coordinate_offset + flatten_row_major(i...)`, and zero
    /// otherwise. For example, a two-element value at offset `0` followed by a scalar value at offset `2` produces
    /// three packed directions whose two fragments are:
    ///
    /// ```text
    /// two_element_value = [[1, 0],
    ///                      [0, 1],
    ///                      [0, 0]]
    /// scalar_value      = [0, 0, 1]
    /// ```
    ///
    /// Forward mode Jacobians use these values as packed Jacobian-Vector Product (JVP) tangents, while reverse mode
    /// Jacobians use them as packed Vector-Jacobian Product (VJP) cotangents. Implementations construct the basis
    /// through ordinary context/value capabilities so a staging context records the constituent operations directly
    /// in the surrounding program.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context in which to construct the basis value.
    ///   - `coordinate_type`: Type whose finite coordinate space is being enumerated.
    ///   - `value_type`: Type of the basis values. Forward bases use the primal tangent type,
    ///     while reverse bases use the coordinate type's cotangent type.
    ///   - `coordinate_offset`: Index of `coordinate_type`'s first coordinate in the global coordinate space.
    ///   - `coordinate_count`: Total number of coordinates across the differentiated structure.
    fn coordinate_basis(
        context: &C,
        coordinate_type: &Self,
        value_type: &Self,
        coordinate_offset: usize,
        coordinate_count: usize,
    ) -> Result<Self::PackedValue, DifferentiationError>;

    /// Wraps an ordinary value as a packed replay value that is shared unchanged by every packed coordinate direction.
    /// Unlike [`coordinate_basis`](Self::coordinate_basis), this function does not introduce a mapped direction axis.
    /// It is instead used for derivative-program inputs such as residuals that do not vary between replay directions.
    ///
    /// # Parameters
    ///
    ///   - `value`: Ordinary value to share across all packed coordinate directions.
    fn replicated(value: C::Value) -> Self::PackedValue;

    /// Evaluates a derivative-[`Program`](crate::Program) [`Region`](crate::Region) once across all packed coordinate
    /// directions. Inputs constructed by [`coordinate_basis`](Self::coordinate_basis) vary across directions, while
    /// inputs constructed by [`replicated`](Self::replicated) are shared. The returned values must preserve the
    /// region's declared output order and retain enough direction-axis information for Jacobian block extraction.
    /// Implementations must replay nested regions using the arena owned by `region`.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context in which to evaluate the derivative region.
    ///   - `region`: Derivative-program entry region, including access to its owning nested-region arena.
    ///   - `packed_direction_count`: Number of coordinate directions represented by `inputs`.
    ///   - `inputs`: Packed values in the derivative region's declared input order.
    fn replay_derivative_region(
        context: &C,
        region: RegionRef<'_, C::Constant, C::Operation>,
        packed_direction_count: usize,
        inputs: Vec<Self::PackedValue>,
    ) -> Result<Vec<Self::PackedValue>, DifferentiationError>;

    /// Validates the physical type of one forward over reverse dense Hessian block. Hessian blocks arrive as the values
    /// of the outer forward Jacobian rather than through a Hessian-specific extractor, so this combined layout check
    /// is the one block validation that cannot live inside
    /// [`extract_forward_jacobian_block`](Self::extract_forward_jacobian_block) or
    /// [`extract_reverse_jacobian_block`](Self::extract_reverse_jacobian_block), which validate their own results.
    /// The expected block consists of the output coordinate axes, followed by the first input's cotangent value axes,
    /// followed by the second input's coordinate axes. Layout metadata does not affect validation.
    ///
    /// # Example
    ///
    /// For an output with shape `[2]` and first and second inputs with shapes `[3]` and `[4]`, respectively, the
    /// expected Hessian block shape is `[2, 3, 4]`.
    ///
    /// # Parameters
    ///
    ///   - `block_type`: Physical type of the materialized second-derivative value.
    ///   - `output_type`: Type of the differentiated output leaf whose coordinate axes prefix the block.
    ///   - `first_input_type`: First input-leaf type whose cotangent supplies the block values.
    ///   - `second_input_type`: Second input-leaf type whose coordinate axes suffix the block.
    fn validate_hessian_block_type(
        block_type: &Self,
        output_type: &Self,
        first_input_type: &Self,
        second_input_type: &Self,
    ) -> Result<(), DifferentiationError>;

    /// Extracts one output/input Jacobian block from a packed forward mode pushforward result. The method selects the
    /// packed directions belonging to `input_type`, restores its coordinate axes, places those axes after the output
    /// tangent value axes, and validates the resulting block type.
    ///
    /// # Examples
    ///
    /// For a function from an input with shape `[2]` to an output with shape `[3]`, this method extracts a Jacobian
    /// block with shape `[3, 2]` from the two packed input-coordinate directions.
    ///
    /// # Parameters
    ///
    ///   - `packed_output`: Packed pushforward result for one output value.
    ///   - `packed_direction_count`: Total number of packed input-coordinate directions.
    ///   - `input_coordinate_offset`: Index of the first packed direction belonging to `input_type`.
    ///   - `input_type`: Differentiated input-leaf type.
    ///   - `output_type`: Differentiated output-leaf type.
    fn extract_forward_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        input_coordinate_offset: usize,
        input_type: &Self,
        output_type: &Self,
    ) -> Result<C::Value, DifferentiationError>;

    /// Extracts one output/input Jacobian block from a packed reverse mode pullback result. The method selects the
    /// packed directions belonging to `output_type`, restores its coordinate axes before the input cotangent value
    /// axes, and validates the resulting block type.
    ///
    /// # Examples
    ///
    /// For a function from an input with shape `[2]` to an output with shape `[3]`, this method extracts a Jacobian
    /// block with shape `[3, 2]` from the three packed output-coordinate directions.
    ///
    /// # Parameters
    ///
    ///   - `packed_output`: Packed pullback result for one input value.
    ///   - `packed_direction_count`: Total number of packed output-coordinate directions.
    ///   - `output_coordinate_offset`: Index of the first packed direction belonging to `output_type`.
    ///   - `output_type`: Differentiated output-leaf type.
    ///   - `input_type`: Differentiated input-leaf type.
    fn extract_reverse_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        output_coordinate_offset: usize,
        output_type: &Self,
        input_type: &Self,
    ) -> Result<C::Value, DifferentiationError>;
}

impl<C: Context<Type = ArrayType>> DenseDifferentiableType<C> for ArrayType
where
    C: Zero<C::Value> + One<C::Value> + Iota<C::Value> + Fill<u64, C::Value>,
    C::Value: Add + Mul + Compare<C::Value> + Select + Broadcast + Reshape + Slice + Transpose,
    C::Operation: BatchableOperation<C, ArrayBatchingPolicy>
        + BatchableOperation<TracingContext<C::Constant, C::Operation>, ArrayBatchingPolicy>
        + From<TransposeOperation>
        + From<BroadcastOperation>,
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = ArrayType, Constant = C::Constant, Operation = C::Operation>,
{
    type PackedValue = ArrayBatch<C::Value>;

    #[inline]
    fn coordinate_space_dimension(
        r#type: &Self,
        transform: DerivativeTransform,
        role: DifferentiationParameterRole,
        path: &ParameterPath,
    ) -> Result<usize, DifferentiationError> {
        array_coordinate_space_dimension(r#type, transform, role, path)
    }

    #[inline]
    fn coordinate_basis(
        context: &C,
        coordinate_type: &Self,
        value_type: &Self,
        coordinate_offset: usize,
        coordinate_count: usize,
    ) -> Result<Self::PackedValue, DifferentiationError> {
        let value = array_coordinate_basis(context, coordinate_type, value_type, coordinate_offset, coordinate_count)?;
        Ok(ArrayBatch::new(value, Some(0)).map_err(ProgramError::from)?)
    }

    #[inline]
    fn replicated(value: C::Value) -> Self::PackedValue {
        ArrayBatch::replicated(value)
    }

    #[inline]
    fn replay_derivative_region(
        context: &C,
        region: RegionRef<'_, C::Constant, C::Operation>,
        packed_direction_count: usize,
        inputs: Vec<Self::PackedValue>,
    ) -> Result<Vec<Self::PackedValue>, DifferentiationError> {
        let context = BatchingContext::new(context.clone(), packed_direction_count);
        Ok(ArrayBatchingPolicy::batch_region(&context, region, inputs).map_err(ProgramError::from)?)
    }

    #[inline]
    fn validate_hessian_block_type(
        block_type: &Self,
        output_type: &Self,
        first_input_type: &Self,
        second_input_type: &Self,
    ) -> Result<(), DifferentiationError> {
        array_validate_hessian_block_type(
            DerivativeTransform::Hessian,
            block_type,
            first_input_type,
            &[output_type],
            &[second_input_type],
        )
    }

    #[inline]
    fn extract_forward_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        input_coordinate_offset: usize,
        input_type: &Self,
        output_type: &Self,
    ) -> Result<C::Value, DifferentiationError> {
        array_extract_forward_jacobian_block(
            packed_output,
            packed_direction_count,
            input_coordinate_offset,
            input_type,
            output_type,
        )
    }

    #[inline]
    fn extract_reverse_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        output_coordinate_offset: usize,
        output_type: &Self,
        input_type: &Self,
    ) -> Result<C::Value, DifferentiationError> {
        array_extract_reverse_jacobian_block(
            packed_output,
            packed_direction_count,
            output_coordinate_offset,
            output_type,
            input_type,
        )
    }
}

impl<C: ContextProjection<ArrayType, Type = ArrayIrType>> DenseDifferentiableType<C> for ArrayIrType
where
    C::Constant: ValueProjection<DimensionType, Projected = DimensionValue>,
    <C::Value as ValueProjection<ArrayType>>::Projected: Add
        + Mul
        + Compare<<C::Value as ValueProjection<ArrayType>>::Projected>
        + Select
        + Broadcast
        + Reshape
        + Slice
        + Transpose,
    ProjectedContext<C, ArrayType>: Context<Type = ArrayType, Value = <C::Value as ValueProjection<ArrayType>>::Projected>
        + Zero<<C::Value as ValueProjection<ArrayType>>::Projected>
        + One<<C::Value as ValueProjection<ArrayType>>::Projected>
        + Iota<<C::Value as ValueProjection<ArrayType>>::Projected>
        + Fill<u64, <C::Value as ValueProjection<ArrayType>>::Projected>,
    ArrayIrBatchingPolicy:
        RecursiveBatchingPolicy<C> + BatchingPolicy<C, Batch = ArrayIrBatch<C::Value>, Extent = C::Value>,
{
    // Array IR leaves support dense derivatives when they are arrays with static shapes, exactly like `ArrayType`
    // leaves. Coordinate bases and derivative blocks are computed in the array projection of the context, while the
    // packed replay batches the derivative region in the array IR universe itself, whose mapped axis extent is a
    // first-class (static) dimension. First-class dimensions and references have no finite coordinate space.

    type PackedValue = ArrayIrBatch<C::Value>;

    fn coordinate_space_dimension(
        r#type: &Self,
        transform: DerivativeTransform,
        role: DifferentiationParameterRole,
        path: &ParameterPath,
    ) -> Result<usize, DifferentiationError> {
        match r#type {
            Self::Array(r#type) => array_coordinate_space_dimension(r#type, transform, role, path),
            Self::Dimension(_) | Self::Reference(_) => Err(DifferentiationError::NonFiniteCoordinateSpace {
                transform,
                role,
                path: path.to_string(),
                r#type: r#type.to_string(),
            }),
        }
    }

    fn coordinate_basis(
        context: &C,
        coordinate_type: &Self,
        value_type: &Self,
        coordinate_offset: usize,
        coordinate_count: usize,
    ) -> Result<Self::PackedValue, DifferentiationError> {
        let value = array_coordinate_basis(
            &ProjectedContext::<C, ArrayType>::new(context.clone()),
            array_member(coordinate_type)?,
            array_member(value_type)?,
            coordinate_offset,
            coordinate_count,
        )?;
        Ok(ArrayIrBatch::new(ValueProjection::<ArrayType>::from_projected(value), Some(0))
            .map_err(ProgramError::from)?)
    }

    #[inline]
    fn replicated(value: C::Value) -> Self::PackedValue {
        ArrayIrBatch::replicated(value)
    }

    fn replay_derivative_region(
        context: &C,
        region: RegionRef<'_, C::Constant, C::Operation>,
        packed_direction_count: usize,
        inputs: Vec<Self::PackedValue>,
    ) -> Result<Vec<Self::PackedValue>, DifferentiationError> {
        let extent = DimensionValue::constant(packed_direction_count).map_err(TypeError::from)?;
        let extent = context.lift(ValueProjection::<DimensionType>::from_projected(extent))?;
        let context = BatchingContext::<C, ArrayIrBatchingPolicy>::with_policy(context.clone(), extent);
        Ok(ArrayIrBatchingPolicy::batch_region(&context, region, inputs).map_err(ProgramError::from)?)
    }

    #[inline]
    fn validate_hessian_block_type(
        block_type: &Self,
        output_type: &Self,
        first_input_type: &Self,
        second_input_type: &Self,
    ) -> Result<(), DifferentiationError> {
        let block_type = array_member(block_type)?;
        let output_type = array_member(output_type)?;
        let first_input_type = array_member(first_input_type)?;
        let second_input_type = array_member(second_input_type)?;
        array_validate_hessian_block_type(
            DerivativeTransform::Hessian,
            block_type,
            first_input_type,
            &[output_type],
            &[second_input_type],
        )
    }

    fn extract_forward_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        input_coordinate_offset: usize,
        input_type: &Self,
        output_type: &Self,
    ) -> Result<C::Value, DifferentiationError> {
        let value = array_extract_forward_jacobian_block(
            &projected_array_batch(packed_output)?,
            packed_direction_count,
            input_coordinate_offset,
            array_member(input_type)?,
            array_member(output_type)?,
        )?;
        Ok(ValueProjection::<ArrayType>::from_projected(value))
    }

    fn extract_reverse_jacobian_block(
        packed_output: &Self::PackedValue,
        packed_direction_count: usize,
        output_coordinate_offset: usize,
        output_type: &Self,
        input_type: &Self,
    ) -> Result<C::Value, DifferentiationError> {
        let value = array_extract_reverse_jacobian_block(
            &projected_array_batch(packed_output)?,
            packed_direction_count,
            output_coordinate_offset,
            array_member(output_type)?,
            array_member(input_type)?,
        )?;
        Ok(ValueProjection::<ArrayType>::from_projected(value))
    }
}

/// Returns the [`DenseDifferentiableType::coordinate_space_dimension`] of an array of type `r#type`, shared by the
/// [`ArrayType`] and [`ArrayIrType`] implementations.
fn array_coordinate_space_dimension(
    r#type: &ArrayType,
    transform: DerivativeTransform,
    role: DifferentiationParameterRole,
    path: &ParameterPath,
) -> Result<usize, DifferentiationError> {
    let shape = r#type.static_shape().ok_or_else(|| DifferentiationError::NonFiniteCoordinateSpace {
        transform,
        role,
        path: path.to_string(),
        r#type: r#type.to_string(),
    })?;
    if shape.dimensions().contains(&0) {
        return Ok(0);
    }
    shape.dimensions().iter().copied().try_fold(1usize, |count, size| {
        count.checked_mul(size).ok_or_else(|| DifferentiationError::CoordinateCountOverflow {
            transform,
            role,
            path: path.to_string(),
            r#type: r#type.to_string(),
        })
    })
}

/// Constructs the [`DenseDifferentiableType::coordinate_basis`] of an array in `context` with its packed directions
/// along the leading axis, shared by the [`ArrayType`] and [`ArrayIrType`] implementations.
fn array_coordinate_basis<C>(
    context: &C,
    coordinate_type: &ArrayType,
    value_type: &ArrayType,
    coordinate_offset: usize,
    coordinate_count: usize,
) -> Result<C::Value, DifferentiationError>
where
    C: Context<Type = ArrayType> + Zero<C::Value> + One<C::Value> + Iota<C::Value> + Fill<u64, C::Value>,
    C::Value: Add + Mul + Compare<C::Value> + Select + Reshape,
{
    if coordinate_type.shape() != value_type.shape() {
        return Err(TypeError::invalid(format!(
            "coordinate basis type {coordinate_type} and value type {value_type} have different shapes",
        ))
        .into());
    }
    let cotangent_data_type = value_type.data_type().cotangent()?;
    if cotangent_data_type.is_zero_space() {
        return Err(TypeError::invalid(format!(
            "coordinate basis requires a differentiable value type but got {value_type}",
        ))
        .into());
    }
    if cotangent_data_type != value_type.data_type() {
        return Err(TypeError::invalid(format!(
            "coordinate basis values of type {} cannot represent their own cotangents; use {} instead",
            value_type,
            value_type.clone().with_data_type(cotangent_data_type),
        ))
        .into());
    }
    let value_dimensions = value_type.static_shape().ok_or_else(|| {
        TypeError::invalid(format!("coordinate basis requires a fully static value type but got {value_type}"))
    })?;
    let value_coordinate_count = if value_dimensions.dimensions().contains(&0) {
        0
    } else {
        value_dimensions.dimensions().iter().copied().try_fold(1usize, |count, size| {
            count.checked_mul(size).ok_or_else(|| {
                TypeError::invalid(format!("coordinate count overflows usize for value type {value_type}"))
            })
        })?
    };
    let coordinate_end = coordinate_offset
        .checked_add(value_coordinate_count)
        .ok_or_else(|| TypeError::invalid(format!("coordinate range overflows usize for value type {value_type}")))?;
    if coordinate_end > coordinate_count {
        return Err(TypeError::invalid(format!(
            "coordinate range [{coordinate_offset}, {coordinate_end}) exceeds coordinate count {coordinate_count}",
        ))
        .into());
    }

    // The validation above is host-side and stages nothing, so the provenance scopes entered below cover exactly
    // the primitive instructions that construct the basis value.
    let expected_type = value_type.with_inserted_dimension(0, Dimension::Static(coordinate_count))?;
    let value = context.invoke_with_provenance_scope(ProvenanceScope::new("ryft"), || {
        context.invoke_with_provenance_scope(ProvenanceScope::new("differentiation"), || {
            context.invoke_with_provenance_scope(
                ProvenanceScope::new("coordinate_basis"),
                || -> Result<C::Value, DifferentiationError> {
                    if value_coordinate_count == 0 {
                        Ok(context.zero(&expected_type)?)
                    } else {
                        // Prefer a rank-independent rectangular identity fragment. Plan both reshapes before
                        // emitting values so this path is used only when flattening preserves the exact output
                        // placement and layout type.
                        let rectangular_shape = Shape::new(vec![
                            Dimension::Static(coordinate_count),
                            Dimension::Static(value_coordinate_count),
                        ]);
                        let rectangular_type = if expected_type.layout().is_none() {
                            expected_type.reshape(rectangular_shape).ok()
                        } else {
                            None
                        };
                        let rectangular_plan = rectangular_type.and_then(|rectangular_type| {
                            let output_sharding =
                                expected_type.sharding().filter(|sharding| !sharding.references_auto_axis()).cloned();
                            rectangular_type
                                .reshape_with_output_sharding(expected_type.shape().clone(), output_sharding.clone())
                                .is_ok_and(|restored_type| restored_type == expected_type)
                                .then_some((rectangular_type, output_sharding))
                        });
                        if let Some((rectangular_type, output_sharding)) = rectangular_plan {
                            let index_type = rectangular_type.clone().with_data_type(DataType::U64);
                            let direction_index = context.iota(&index_type, 0)?;
                            let mut value_coordinate_index = context.iota(&index_type, 1)?;
                            if coordinate_offset != 0 {
                                let offset =
                                    u64::try_from(coordinate_offset).map_err(|_| ProgramError::InvalidArgument {
                                        message: format!("coordinate offset {coordinate_offset} does not fit in u64"),
                                    })?;
                                value_coordinate_index =
                                    value_coordinate_index.add(&context.fill(&index_type, offset)?)?;
                            }
                            let selected =
                                direction_index.compare(&value_coordinate_index, ComparisonDirection::Equal)?;
                            let zero = context.zero(&rectangular_type)?;
                            let one = context.one(&rectangular_type)?;
                            Ok(selected
                                .select(&one, &zero)?
                                .reshape_with_output_sharding(expected_type.shape().clone(), output_sharding)?)
                        } else {
                            // Flattening is not a placement-preserving reshape for every explicit layout or
                            // non-contiguous and unconstrained sharding. Construct the same row-major coordinates
                            // directly in the output shape.
                            let index_type = expected_type.clone().with_data_type(DataType::U64);
                            let direction_index = context.iota(&index_type, 0)?;
                            let mut flat_coordinate: Option<C::Value> = None;
                            let mut stride = 1u64;
                            for (value_axis, dimension_size) in
                                value_dimensions.dimensions().iter().copied().enumerate().rev()
                            {
                                let coordinate = context.iota(&index_type, value_axis + 1)?;
                                let coordinate = if stride == 1 {
                                    coordinate
                                } else {
                                    coordinate.mul(&context.fill(&index_type, stride)?)?
                                };
                                flat_coordinate = Some(match flat_coordinate {
                                    Some(accumulated) => accumulated.add(&coordinate)?,
                                    None => coordinate,
                                });
                                stride = stride
                                    .checked_mul(u64::try_from(dimension_size).map_err(|_| {
                                        ProgramError::InvalidArgument {
                                            message: format!("value dimension {dimension_size} does not fit in u64"),
                                        }
                                    })?)
                                    .ok_or_else(|| ProgramError::InvalidArgument {
                                        message: format!("coordinate count overflows u64 for value type {value_type}"),
                                    })?;
                            }
                            let mut flat_coordinate =
                                flat_coordinate.map_or_else(|| context.fill(&index_type, 0u64), Ok)?;
                            if coordinate_offset != 0 {
                                let offset =
                                    u64::try_from(coordinate_offset).map_err(|_| ProgramError::InvalidArgument {
                                        message: format!("coordinate offset {coordinate_offset} does not fit in u64"),
                                    })?;
                                flat_coordinate = flat_coordinate.add(&context.fill(&index_type, offset)?)?;
                            }
                            let selected = direction_index.compare(&flat_coordinate, ComparisonDirection::Equal)?;
                            let one = context.one(&expected_type)?;
                            let zero = context.zero(&expected_type)?;
                            Ok(selected.select(&one, &zero)?)
                        }
                    }
                },
            )
        })
    })?;

    if value.r#type().as_ref() != &expected_type {
        return Err(TypeError::invalid(format!(
            "coordinate basis for value type {} has type {} but expected {}",
            value_type,
            value.r#type().as_ref(),
            expected_type,
        ))
        .into());
    }

    Ok(value)
}

/// Validates that `block_type` is the [`ArrayType`] expected for a materialized derivative block. The expected
/// shape consists of every static coordinate dimension in `prefix_coordinate_types`, followed by the dimensions of
/// the differential value type, followed by every static coordinate dimension in `suffix_coordinate_types`. For a
/// Hessian, `value_type` is the first input type, whose non-trivial cotangent type supplies the differential values.
/// For a Jacobian, `value_type` is already the differential value type. The expected type keeps that differential
/// type's element type, memory space, and sharding. Inserted coordinate dimensions are replicated in its sharding.
/// Layout metadata is ignored because derivative materialization may change physical storage order without changing
/// the logical block type.
///
/// Returns [`DifferentiationError::NonFiniteCoordinateSpace`] if a coordinate type does not have a fully static
/// shape, propagates errors from computing a Hessian input's cotangent type, or returns a [`TypeError`] wrapped in
/// [`DifferentiationError`] if that cotangent type is trivial or `block_type` differs from the expected type after
/// removing layout metadata.
///
/// # Parameters
///
///   - `transform`: Derivative transform, selecting Hessian cotangent conversion and identifying coordinate-space
///     errors.
///   - `block_type`: Actual type of the materialized derivative block.
///   - `value_type`: First input type for a Hessian, or per-coordinate differential value type for a Jacobian.
///   - `prefix_coordinate_types`: Coordinate types whose static dimensions must precede the `value_type` dimensions,
///     in slice order.
///   - `suffix_coordinate_types`: Coordinate types whose static dimensions must follow the `value_type` dimensions,
///     in slice order.
fn array_validate_hessian_block_type(
    transform: DerivativeTransform,
    block_type: &ArrayType,
    value_type: &ArrayType,
    prefix_coordinate_types: &[&ArrayType],
    suffix_coordinate_types: &[&ArrayType],
) -> Result<(), DifferentiationError> {
    let mut expected_type = match transform {
        DerivativeTransform::Hessian => {
            let cotangent_type = value_type.cotangent()?;
            if cotangent_type.is_zero_space() {
                return Err(TypeError::invalid(format!("hessian input type {value_type} has no cotangent type")).into());
            }
            cotangent_type
        }
        DerivativeTransform::JacobianForward | DerivativeTransform::JacobianReverse => value_type.clone(),
    }
    .with_layout(None);
    let mut prefix_index = 0;
    for (coordinate_type, is_prefix) in prefix_coordinate_types
        .iter()
        .map(|r#type| (*r#type, true))
        .chain(suffix_coordinate_types.iter().map(|r#type| (*r#type, false)))
    {
        let coordinate_shape =
            coordinate_type.static_shape().ok_or_else(|| DifferentiationError::NonFiniteCoordinateSpace {
                transform,
                role: DifferentiationParameterRole::Derivative,
                path: ParameterPath::root().to_string(),
                r#type: coordinate_type.to_string(),
            })?;
        for size in coordinate_shape.dimensions() {
            let index = if is_prefix { prefix_index } else { expected_type.rank() };
            expected_type = expected_type.with_inserted_dimension(index, Dimension::Static(*size))?;
            if is_prefix {
                prefix_index += 1;
            }
        }
    }
    let block_type_without_layout = block_type.clone().with_layout(None);
    if block_type_without_layout != expected_type {
        return Err(
            TypeError::invalid(format!("derivative block has type {block_type} but expected {expected_type}")).into()
        );
    }
    Ok(())
}

/// Extracts one [`DenseDifferentiableType::extract_forward_jacobian_block`] from a packed array, shared by the
/// [`ArrayType`] and [`ArrayIrType`] implementations.
fn array_extract_forward_jacobian_block<V: Value<Type = ArrayType> + Broadcast + Reshape + Slice + Transpose>(
    packed_output: &ArrayBatch<V>,
    packed_direction_count: usize,
    input_coordinate_offset: usize,
    input_type: &ArrayType,
    output_type: &ArrayType,
) -> Result<V, DifferentiationError> {
    let input_shape = input_type.static_shape().ok_or_else(|| DifferentiationError::NonFiniteCoordinateSpace {
        transform: DerivativeTransform::JacobianForward,
        role: DifferentiationParameterRole::Input,
        path: ParameterPath::root().to_string(),
        r#type: input_type.to_string(),
    })?;
    let output_shape = output_type.static_shape().ok_or_else(|| DifferentiationError::NonFiniteCoordinateSpace {
        transform: DerivativeTransform::JacobianForward,
        role: DifferentiationParameterRole::Output,
        path: ParameterPath::root().to_string(),
        r#type: output_type.to_string(),
    })?;
    let output_tangent_type = output_type.tangent()?;
    if output_tangent_type.is_zero_space() {
        return Err(
            TypeError::invalid(format!("forward Jacobian output type {output_type} has no tangent type")).into()
        );
    }
    let value = unpack_coordinate_range(
        packed_output,
        packed_direction_count,
        input_coordinate_offset,
        input_shape.dimensions(),
        &output_tangent_type,
    )?;
    let permutation = (input_shape.rank()..input_shape.rank() + output_shape.rank())
        .chain(0..input_shape.rank())
        .collect::<Vec<_>>();
    let value = value.transpose(permutation)?;
    array_validate_hessian_block_type(
        DerivativeTransform::JacobianForward,
        value.r#type().as_ref(),
        &output_tangent_type,
        &[],
        &[input_type],
    )?;
    Ok(value)
}

/// Extracts one [`DenseDifferentiableType::extract_reverse_jacobian_block`] from a packed array, shared by the
/// [`ArrayType`] and [`ArrayIrType`] implementations.
fn array_extract_reverse_jacobian_block<V: Value<Type = ArrayType> + Broadcast + Reshape + Slice + Transpose>(
    packed_output: &ArrayBatch<V>,
    packed_direction_count: usize,
    output_coordinate_offset: usize,
    output_type: &ArrayType,
    input_type: &ArrayType,
) -> Result<V, DifferentiationError> {
    let output_shape = output_type.static_shape().ok_or_else(|| DifferentiationError::NonFiniteCoordinateSpace {
        transform: DerivativeTransform::JacobianReverse,
        role: DifferentiationParameterRole::Output,
        path: ParameterPath::root().to_string(),
        r#type: output_type.to_string(),
    })?;
    let input_cotangent_type = input_type.cotangent()?;
    if input_cotangent_type.is_zero_space() {
        return Err(
            TypeError::invalid(format!("reverse Jacobian input type {input_type} has no cotangent type")).into()
        );
    }
    let value = unpack_coordinate_range(
        packed_output,
        packed_direction_count,
        output_coordinate_offset,
        output_shape.dimensions(),
        &input_cotangent_type,
    )?;
    array_validate_hessian_block_type(
        DerivativeTransform::JacobianReverse,
        value.r#type().as_ref(),
        &input_cotangent_type,
        &[output_type],
        &[],
    )?;
    Ok(value)
}

/// Returns the [`ArrayType`] member of `r#type`, which dense derivatives over [`ArrayIrType`] leaves require.
fn array_member(r#type: &ArrayIrType) -> Result<&ArrayType, DifferentiationError> {
    <&ArrayType>::try_from(r#type).map_err(|_| {
        TypeError::invalid(format!("dense derivatives require array leaves but got a leaf of type {}", r#type)).into()
    })
}

/// Returns the array projection of a packed [`ArrayIrBatch`], which keeps its mapped axis.
fn projected_array_batch<V: ValueProjection<ArrayType, Type = ArrayIrType>>(
    batch: &ArrayIrBatch<V>,
) -> Result<ArrayBatch<V::Projected>, DifferentiationError>
where
    V::Projected: Value<Type = ArrayType>,
{
    let value = ValueProjection::<ArrayType>::into_projected(batch.value().clone())?;
    Ok(ArrayBatch::new(value, batch.batch_axis()).map_err(ProgramError::from)?)
}

/// Extracts one value's coordinate directions from `packed_output` and restores their logical coordinate shape. The
/// packed direction axis is first aligned to physical axis `0`, broadcasting a replicated output when necessary. The
/// function then verifies that the unbatched value type equals `expected_value_type` after ignoring layout metadata,
/// slices the consecutive directions beginning at `coordinate_offset`, and reshapes that leading range into
/// `coordinate_shape`. The returned value therefore has `coordinate_shape` followed by the dimensions of
/// `expected_value_type`. A coordinate shape containing a zero dimension selects an empty range, while a
/// scalar coordinate shape selects one direction. Returns a [`ProgramError`] if axis alignment, type validation,
/// coordinate-count arithmetic, slicing, or reshaping fails.
///
/// # Parameters
///
///   - `packed_output`: Derivative replay output whose batch representation is interpreted over the packed coordinate
///     directions.
///   - `packed_direction_count`: Total number of coordinate directions represented by `packed_output`.
///   - `coordinate_offset`: Index of the first packed direction belonging to the value being extracted.
///   - `coordinate_shape`: Static logical shape whose flattened coordinates occupy the selected direction range.
///   - `expected_value_type`: Expected type of each unpacked derivative value, excluding the packed direction axis.
fn unpack_coordinate_range<V: Value<Type = ArrayType> + Broadcast + Reshape + Slice + Transpose>(
    packed_output: &ArrayBatch<V>,
    packed_direction_count: usize,
    coordinate_offset: usize,
    coordinate_shape: &[usize],
    expected_value_type: &ArrayType,
) -> Result<V, ProgramError> {
    let aligned = packed_output.match_axis(0, packed_direction_count, ShardingDimension::Replicated)?;
    let actual_item_type = aligned.unbatched_type();
    if actual_item_type.clone().with_layout(None) != expected_value_type.clone().with_layout(None) {
        return Err(TypeError::invalid(format!(
            "batched derivative output has per-item type {actual_item_type} but expected {expected_value_type}",
        ))
        .into());
    }
    let item_shape = expected_value_type.static_shape().ok_or_else(|| {
        TypeError::invalid(format!(
            "Jacobian or Hessian materialization requires a fully static array shape but got {expected_value_type}",
        ))
    })?;
    let coordinate_shape = Shape::new(coordinate_shape.iter().copied().map(Dimension::Static).collect());
    let coordinate_count = coordinate_shape.element_count()?.unwrap();
    let coordinate_limit = coordinate_offset
        .checked_add(coordinate_count)
        .ok_or_else(|| ProgramError::InvalidArgument { message: "coordinate range overflows usize".to_string() })?;
    let physical_type = aligned.r#type();
    let physical_shape = physical_type.static_shape().ok_or_else(|| {
        TypeError::invalid(format!(
            "Jacobian or Hessian materialization requires a fully static array shape but got {physical_type}",
        ))
    })?;
    let mut start_indices = vec![0; physical_shape.rank()];
    start_indices[0] = coordinate_offset;
    let mut limit_indices = physical_shape.dimensions().to_vec();
    limit_indices[0] = coordinate_limit;
    let strides = vec![1; limit_indices.len()];
    let sliced = aligned.value().slice(&start_indices, &limit_indices, &strides)?;
    let reshaped_shape = Shape::new(
        coordinate_shape
            .dimensions()
            .iter()
            .cloned()
            .chain(item_shape.dimensions().iter().copied().map(Dimension::Static))
            .collect(),
    );
    sliced.reshape(reshaped_shape)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::DataType::*;
    use crate::arrays::{
        Array, ArrayBatch, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayReference, ArrayType, Dimension,
        DimensionBounds, DimensionVariable, Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType, Shape, Sharding,
        ShardingDimension, ShardingError, StridedLayout, UnreducedKind, f6e2m3fn, f8e8m0fnu,
    };
    use crate::batching::BatchAxis;
    use crate::contexts::EagerContext;
    use crate::operations::{ConvertElementType, DimensionToScalar};
    use crate::programs::{Operation, ProgramRenderingMode, Provenance, ReferenceType};
    use crate::tracing::{Tracer, TracingContext};

    use super::*;

    /// Eager array IR context for the dense differentiation adapters.
    type ArrayIrEagerContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    #[test]
    fn test_data_type_differential_representations() {
        let non_differentiable = [Token, Boolean, I1, I2, I4, I8, I16, I32, I64, U1, U2, U4, U8, U16, U32, U64];
        for data_type in non_differentiable {
            assert_eq!(data_type.tangent(), Ok(Zero));
            assert_eq!(data_type.cotangent(), Ok(Zero));
        }
        assert!(Zero.is_zero_space());
        assert_eq!(Zero.tangent(), Ok(Zero));
        assert_eq!(Zero.cotangent(), Ok(Zero));

        let self_differentiable = [
            F4E2M1FN,
            F6E2M3FN,
            F6E3M2FN,
            F8E3M4,
            F8E4M3,
            F8E4M3FN,
            F8E4M3FNUZ,
            F8E4M3B11FNUZ,
            F8E5M2,
            F8E5M2FNUZ,
            BF16,
            F16,
            F32,
            F64,
            C64,
            C128,
        ];
        for data_type in self_differentiable {
            assert_eq!(data_type.tangent(), Ok(data_type));
            assert_eq!(data_type.cotangent(), Ok(data_type));
            assert!(!data_type.is_zero_space());
        }

        assert_eq!(F8E5M3FNU.tangent(), Ok(F32));
        assert_eq!(F8E5M3FNU.cotangent(), Ok(F32));
        assert_eq!(F8E8M0FNU.tangent(), Ok(F32));
        assert_eq!(F8E8M0FNU.cotangent(), Ok(F32));
    }

    #[test]
    fn test_array_type_tangent() {
        let boolean = ArrayType::new(Boolean, Shape::new(vec![Dimension::Static(4)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![1])));
        assert_eq!(boolean.tangent(), Ok(boolean.clone().with_data_type(Zero).with_layout(None)));

        let token = boolean.clone().with_data_type(Token).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            token.tangent(),
            Ok(boolean.with_data_type(Zero).with_layout(None).with_memory(Memory::Host { pinned: true })),
        );

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let primal = ArrayType::new(F8E8M0FNU, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap()
            .with_layout(Layout::Strided(StridedLayout::new(vec![1])))
            .with_memory(Memory::Host { pinned: true });
        let tangent = primal.clone().with_data_type(F32).with_layout(None);
        assert_eq!(primal.tangent(), Ok(tangent));

        // An explicit physical layout describes how the primal is stored, so the tangent type has none.
        let plain = ArrayType::new(F32, Shape::new(vec![Dimension::Static(4)]));
        let laid_out = plain.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(laid_out.tangent(), Ok(plain));
    }

    #[test]
    fn test_array_type_cotangent() {
        // A non-differentiable element type maps to a zero cotangent space with the same structural metadata.
        let boolean = ArrayType::new(Boolean, Shape::new(vec![Dimension::Static(4)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![1])));
        assert_eq!(boolean.cotangent(), Ok(boolean.clone().with_data_type(Zero).with_layout(None)));

        // A different non-differentiable element representation also clears its element-dependent layout while
        // preserving shape and memory.
        let token = boolean.clone().with_data_type(Token).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            token.cotangent(),
            Ok(boolean.clone().with_data_type(Zero).with_layout(None).with_memory(Memory::Host { pinned: true })),
        );

        // Without a sharding, the cotangent type is the type itself.
        let plain = ArrayType::new(F32, Shape::new(vec![Dimension::Static(4)]));
        assert_eq!(plain.cotangent(), Ok(plain.clone()));

        // With a sharding, the unreduced and reduced axes are swapped.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let unreduced = plain
            .clone()
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::replicated()])
                    .unwrap()
                    .with_unreduced_axes(["x"])
                    .unwrap(),
            )
            .unwrap();
        let reduced = plain
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::replicated()])
                    .unwrap()
                    .with_reduced_axes(["x"])
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(unreduced.cotangent(), Ok(reduced.clone()));
        assert_eq!(reduced.cotangent(), Ok(unreduced.clone()));

        // `E8M0` arrays use `F32` cotangent elements while also transforming sharding and preserving other metadata.
        let e8m0 = unreduced
            .with_data_type(F8E8M0FNU)
            .with_layout(Layout::Strided(StridedLayout::new(vec![1])))
            .with_memory(Memory::Host { pinned: true });
        let e8m0_cotangent = reduced.with_data_type(F32).with_layout(None).with_memory(Memory::Host { pinned: true });
        assert_eq!(e8m0.cotangent(), Ok(e8m0_cotangent));

        // An explicit physical layout describes how the primal is stored, so the cotangent type has none.
        let plain = ArrayType::new(F32, Shape::new(vec![Dimension::Static(4)]));
        let laid_out = plain.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(laid_out.cotangent(), Ok(plain));
    }

    #[test]
    fn test_array_type_cotangent_preserves_intermediate_shape_sharding_relationship() {
        // Shape replacement keeps sharding metadata, so an intermediate descriptor can carry different shape and
        // sharding ranks. Differential metadata transforms preserve that relationship without validating it again.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let unreduced = Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap();
        let reduced = Sharding::replicated(mesh, 1).with_reduced_axes(["x"]).unwrap();
        let source = ArrayType::new_static(F32, [4])
            .with_sharding(unreduced.clone())
            .unwrap()
            .with_shape(Shape::from([2, 2]))
            .with_memory(Memory::Host { pinned: true });
        let expected = ArrayType::new_static(F32, [4])
            .with_sharding(reduced)
            .unwrap()
            .with_shape(Shape::from([2, 2]))
            .with_memory(Memory::Host { pinned: true });
        assert_eq!(source.tangent(), Ok(source.clone()));
        assert_eq!(source.cotangent(), Ok(expected));
        assert_eq!(source.shape(), &Shape::from([2, 2]));
        assert_eq!(source.sharding(), Some(&unreduced));
    }

    #[test]
    fn test_reference_type_differential_representations() {
        // A reference's differential representations wrap the referent's, so a widened element representation and
        // swapped cotangent sharding axes carry over from the referent unchanged.
        let differentiable = ReferenceType::new(ArrayType::new(F32, Shape::new(vec![Dimension::Static(4)])));
        assert!(!differentiable.is_zero_space());
        assert_eq!(differentiable.tangent(), Ok(differentiable.clone()));
        assert_eq!(differentiable.cotangent(), Ok(differentiable));
        let widened = ReferenceType::new(ArrayType::scalar(F8E8M0FNU));
        assert_eq!(widened.tangent(), Ok(ReferenceType::new(ArrayType::scalar(F32))));
        assert_eq!(widened.cotangent(), Ok(ReferenceType::new(ArrayType::scalar(F32))));

        // A reference over a zero-space referent is still not zero-space itself: it keeps a concrete boundary slot
        // because no zero reference can be materialized from its type alone.
        let non_differentiable = ReferenceType::new(ArrayType::scalar(I32));
        assert!(!non_differentiable.is_zero_space());
        assert_eq!(non_differentiable.tangent(), Ok(ReferenceType::new(ArrayType::scalar(Zero))));
        assert_eq!(non_differentiable.cotangent(), Ok(ReferenceType::new(ArrayType::scalar(Zero))));
        assert!(!non_differentiable.tangent().unwrap().is_zero_space());
    }

    #[test]
    fn test_array_ir_type_reference_tangent_and_cotangent() {
        let r#type = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(F32, [4])));
        assert!(!r#type.is_zero_space());
        assert_eq!(r#type.tangent(), Ok(r#type.clone()));
        assert_eq!(r#type.cotangent(), Ok(r#type));

        let non_differentiable = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(I32)));
        let zero_reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(Zero)));
        assert!(!non_differentiable.is_zero_space());
        assert!(!zero_reference.is_zero_space());
        assert_eq!(non_differentiable.tangent(), Ok(zero_reference.clone()));
        assert_eq!(non_differentiable.cotangent(), Ok(zero_reference));
    }

    #[test]
    fn test_sharding_tangent() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["data"]), ShardingDimension::replicated()])
            .unwrap()
            .with_unreduced_axes(["model"])
            .unwrap()
            .with_varying_manual_axes(["manual"])
            .unwrap();
        let primal = ArrayType::new(F32, Shape::new(vec![Dimension::Static(4), Dimension::Static(2)]))
            .with_sharding(sharding.clone())
            .unwrap();

        // Forward tangents follow the primal data flow, so every sharding component remains unchanged.
        assert_eq!(primal.tangent().unwrap().sharding(), Some(&sharding));
    }

    #[test]
    fn test_sharding_cotangent() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("data", 4, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("manual", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["data"]), ShardingDimension::replicated()])
                .unwrap()
                .with_unreduced_axes(["model"])
                .unwrap()
                .with_varying_manual_axes(["manual"])
                .unwrap();

        // The cotangent swaps the unreduced and reduced sets and keeps all other state unchanged.
        let cotangent = sharding.cotangent().unwrap();
        assert_eq!(cotangent.dimensions(), sharding.dimensions());
        assert_eq!(cotangent.unreduced_axes(), &BTreeSet::new());
        assert_eq!(cotangent.reduced_axes(), &BTreeSet::from(["model".to_string()]));
        assert_eq!(cotangent.varying_manual_axes(), &BTreeSet::from(["manual".to_string()]));

        // The swap is an involution.
        assert_eq!(cotangent.cotangent().unwrap(), sharding);

        // Shardings without reduction state are their own cotangents.
        let replicated = Sharding::replicated(mesh, 2);
        assert_eq!(replicated.cotangent().unwrap(), replicated);

        // Only sums are self-dual, so a value that is unreduced with another kind has no cotangent.
        let maximum = sharding.with_unreduced_kind(UnreducedKind::Max).unwrap();
        assert_eq!(maximum.cotangent(), Err(ShardingError::UndefinedUnreducedCotangent { kind: UnreducedKind::Max }));
        let maximum_type = ArrayType::new_static(F32, [4, 6]).with_sharding(maximum.clone()).unwrap();
        assert_eq!(
            maximum_type.cotangent(),
            Err(DifferentiationError::UndefinedCotangentType { primal_type: maximum_type.to_string() }),
        );
    }

    #[test]
    fn test_array_type_accepts_cotangent_seed() {
        let plain = ArrayType::new_static(F32, [4]);
        let sharding = |name, axis_type| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new(name, 2, axis_type).unwrap()]).unwrap();
            Sharding::replicated(mesh, 1)
        };
        let explicit = sharding("q", MeshAxisType::Explicit);
        let named = plain.clone().with_sharding(explicit.clone()).unwrap();
        let different = plain.clone().with_sharding(sharding("r", MeshAxisType::Explicit)).unwrap();
        let automatic = |name| plain.clone().with_sharding(sharding(name, MeshAxisType::Auto)).unwrap();
        assert!(named.accepts_cotangent_seed(&plain));
        assert!(plain.accepts_cotangent_seed(&named));
        assert!(!named.is_interchangeable_with(&plain));
        assert!(!named.accepts_cotangent_seed(&different));
        assert!(automatic("q").accepts_cotangent_seed(&automatic("r")));
        assert!(!named.accepts_cotangent_seed(&automatic("q")));

        for incompatible in [
            plain.clone().with_data_type(F64),
            plain.clone().with_shape(Shape::from([3])),
            plain.clone().with_memory(Memory::Host { pinned: true }),
        ] {
            assert!(!named.accepts_cotangent_seed(&incompatible));
        }
        let unreduced = explicit.clone().with_unreduced_axes(["q"]).unwrap();
        let reduced = explicit.with_reduced_axes(["q"]).unwrap();
        let varying = sharding("manual", MeshAxisType::Manual).with_varying_manual_axes(["manual"]).unwrap();
        for sharding in [unreduced, reduced, varying] {
            let semantic = plain.clone().with_sharding(sharding).unwrap();
            assert!(!plain.accepts_cotangent_seed(&semantic));
            assert!(!semantic.accepts_cotangent_seed(&plain));
        }
    }

    #[test]
    fn test_array_type_coordinate_space_dimension() {
        let transform = DerivativeTransform::JacobianForward;
        let role = DifferentiationParameterRole::Input;
        let path = ParameterPath::root();
        assert_eq!(
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_space_dimension(
                &ArrayType::scalar(F32),
                transform,
                role,
                &path,
            )
            .unwrap(),
            1,
        );
        assert_eq!(
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_space_dimension(
                &ArrayType::new(F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)])),
                transform,
                role,
                &path,
            )
            .unwrap(),
            6,
        );
        assert_eq!(
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_space_dimension(
                &ArrayType::new(
                    F32,
                    Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(usize::MAX), Dimension::Static(0)]),
                ),
                transform,
                role,
                &path,
            )
            .unwrap(),
            0,
        );

        let dynamic_type = ArrayType::new(
            F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("dynamic", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_space_dimension(
                &dynamic_type,
                transform,
                role,
                &path,
            )
            .unwrap_err(),
            DifferentiationError::NonFiniteCoordinateSpace {
                transform,
                role,
                path: path.to_string(),
                r#type: dynamic_type.to_string(),
            },
        );

        let overflowing_type =
            ArrayType::new(F32, Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(2)]));
        assert_eq!(
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_space_dimension(
                &overflowing_type,
                transform,
                role,
                &path,
            )
            .unwrap_err(),
            DifferentiationError::CoordinateCountOverflow {
                transform,
                role,
                path: path.to_string(),
                r#type: overflowing_type.to_string(),
            },
        );
    }

    #[test]
    fn test_array_type_coordinate_basis_uses_the_requested_value_type() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let coordinate_type = ArrayType::scalar(F32)
            .with_sharding(Sharding::new(mesh, Vec::new()).unwrap().with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        let value_type = coordinate_type.cotangent().unwrap();
        let basis =
            <ArrayType as DenseDifferentiableType<EagerContext<Array, ArrayOperation<Array>>>>::coordinate_basis(
                &EagerContext::<Array, ArrayOperation<Array>>::new(),
                &coordinate_type,
                &value_type,
                0,
                1,
            )
            .unwrap();
        assert_eq!(basis.unbatched_type(), value_type);
    }

    #[test]
    fn test_array_type_coordinate_basis_materializes_packed_fragments() {
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();

        // A rank-two value with a non-zero global coordinate offset exercises the rectangular two-iota path.
        let value_type = ArrayType::new(F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &value_type, &value_type, 1, 8)
                .unwrap();
        let expected =
            (0..48).map(|index| if index / 6 == index % 6 + 1 { 1.0f32 } else { 0.0f32 }).collect::<Vec<_>>();
        assert_eq!(basis.value().elements::<f32>().unwrap(), expected);
        assert_eq!(basis.value().r#type().as_ref().static_shape().unwrap().dimensions(), &[8, 2, 3]);
        assert_eq!(basis.batch_axis(), BatchAxis::new(0));

        // Low-precision differential values retain their exact typed zero/one encodings.
        let value_type = ArrayType::new(F6E2M3FN, Shape::new(vec![Dimension::Static(2)]));
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &value_type, &value_type, 1, 4)
                .unwrap();
        let zero = f6e2m3fn::from_bits(0).unwrap();
        let one = f6e2m3fn::from_bits(0x08).unwrap();
        assert_eq!(basis.value().elements::<f6e2m3fn>().unwrap(), vec![zero, zero, one, zero, zero, one, zero, zero]);
    }

    #[test]
    fn test_array_type_coordinate_basis_preserves_non_contiguous_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 3, MeshAxisType::Explicit).unwrap()]).unwrap();
        let value_type = ArrayType::new(F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])]).unwrap(),
            )
            .unwrap();
        let basis = <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(
            &EagerContext::<Array, ArrayOperation<Array>>::new(),
            &value_type,
            &value_type,
            0,
            6,
        )
        .unwrap();
        let expected = (0..36).map(|index| if index / 6 == index % 6 { 1.0f32 } else { 0.0f32 }).collect::<Vec<_>>();
        assert_eq!(basis.value().elements::<f32>().unwrap(), expected);
        assert_eq!(basis.unbatched_type(), value_type);
    }

    #[test]
    fn test_array_type_coordinate_basis_stages_ordinary_primitives() {
        let value_type = ArrayType::new(F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input| {
                let context = input.context().clone();
                let user = input.clone() * input;
                let basis = <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(
                    &context,
                    &value_type,
                    &value_type,
                    0,
                    6,
                )
                .map(ArrayBatch::into_value)
                .map_err(|error| ProgramError::MalformedProgram(error.to_string()))?;
                Ok((user, basis))
            },
            ArrayType::scalar(F32),
        )
        .unwrap();

        assert_eq!(
            program.instructions().iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>(),
            vec!["mul", "iota", "iota", "compare", "zero", "one", "select", "reshape"],
        );

        // Every primitive belonging to basis construction carries the nested framework scopes, while the adjacent
        // user computation staged outside them stays unknown. The validation preceding construction stages nothing,
        // so no partially scoped instructions can appear.
        let coordinate_basis_provenance = Provenance::scope(
            ProvenanceScope::new("ryft"),
            Provenance::scope(
                ProvenanceScope::new("differentiation"),
                Provenance::scope(ProvenanceScope::new("coordinate_basis"), Provenance::unknown()),
            ),
        );
        let provenances = program
            .instructions()
            .iter()
            .map(|instruction| instruction.provenance().clone())
            .collect::<Vec<_>>();
        assert_eq!(provenances[0], Provenance::unknown());
        assert_eq!(provenances[1..], vec![coordinate_basis_provenance; 7]);

        // The diagnostic rendering surfaces the same attribution as a comment-style suffix on every scoped
        // instruction, while the canonical semantic rendering stays suffix-free.
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithProvenance))
                .to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = mul %0 %0
                    %2:u64[6, 6] = iota [type=u64[6, 6], dimension=0] ; provenance=ryft::differentiation::coordinate_basis
                    %3:u64[6, 6] = iota [type=u64[6, 6], dimension=1] ; provenance=ryft::differentiation::coordinate_basis
                    %4:bool[6, 6] = compare [direction=Equal] %2 %3 ; provenance=ryft::differentiation::coordinate_basis
                    %5:f32[6, 6] = zero [type=f32[6, 6]] ; provenance=ryft::differentiation::coordinate_basis
                    %6:f32[6, 6] = one [type=f32[6, 6]] ; provenance=ryft::differentiation::coordinate_basis
                    %7:f32[6, 6] = select %4 %6 %5 ; provenance=ryft::differentiation::coordinate_basis
                    %8:f32[6, 2, 3] = reshape [shape=[6, 2, 3]] %7 ; provenance=ryft::differentiation::coordinate_basis
                in (%1, %8)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_type_coordinate_basis_validates_its_coordinate_range() {
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let boolean_type = ArrayType::scalar(Boolean);
        assert_eq!(
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &boolean_type, &boolean_type, 0, 1)
                .unwrap_err()
                .to_string(),
            "coordinate basis requires a differentiable value type but got bool[]",
        );

        let narrow_type = ArrayType::scalar(F8E8M0FNU);
        assert_eq!(
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &narrow_type, &narrow_type, 0, 1)
                .unwrap_err()
                .to_string(),
            "coordinate basis values of type f8e8m0fnu[] cannot represent their own cotangents; use f32[] instead",
        );

        let dynamic_type = ArrayType::new(
            F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("dynamic", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &dynamic_type, &dynamic_type, 0, 1)
                .unwrap_err()
                .to_string(),
            "coordinate basis requires a fully static value type but got f32[dynamic]",
        );

        let value_type = ArrayType::new(F32, Shape::new(vec![Dimension::Static(3)]));
        assert_eq!(
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&context, &value_type, &value_type, 2, 4)
                .unwrap_err()
                .to_string(),
            "coordinate range [2, 5) exceeds coordinate count 4",
        );
    }

    #[test]
    fn test_array_type_coordinate_basis_handles_zero_sized_values_without_coordinate_overflow() {
        let value_type = ArrayType::new(
            F32,
            Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(usize::MAX), Dimension::Static(0)]),
        );
        let basis = <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(
            &EagerContext::<Array, ArrayOperation<Array>>::new(),
            &value_type,
            &value_type,
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert!(basis.value().elements::<f32>().unwrap().is_empty());
        assert_eq!(basis.unbatched_type(), value_type);
    }

    #[test]
    fn test_array_type_derivative_block_validation_uses_transform_value_types() {
        let error = <ArrayType as DenseDifferentiableType<
            EagerContext<Array, ArrayOperation<Array>>,
        >>::validate_hessian_block_type(
            &ArrayType::new(F32, Shape::new(vec![Dimension::Static(2)])),
            &ArrayType::scalar(F32),
            &ArrayType::scalar(F32),
            &ArrayType::scalar(F32),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "derivative block has type f32[2] but expected f32[]");

        // Forward blocks carry the output leaf's tangent values while reverse blocks carry the input leaf's cotangent
        // values, so a packed replay output that stays in the narrow `f8e8m0fnu` storage type is rejected by both
        // extractors, whose expected per-item type is the widened `f32` differential representation.
        let narrow_type = ArrayType::scalar(F8E8M0FNU);
        let physical_type = ArrayType::new(F8E8M0FNU, Shape::new(vec![Dimension::Static(1)]));
        let packed = ArrayBatch::new(
            Array::from_elements::<f8e8m0fnu>(physical_type, &[2.0].map(|value| f8e8m0fnu::from_f64(value).unwrap()))
                .unwrap(),
            BatchAxis::new(0),
        )
        .unwrap();
        assert_eq!(
            <ArrayType as DenseDifferentiableType<
                EagerContext<Array, ArrayOperation<Array>>,
            >>::extract_forward_jacobian_block(
                &packed,
                1,
                0,
                &narrow_type,
                &narrow_type,
            )
            .unwrap_err()
            .to_string(),
            "batched derivative output has per-item type f8e8m0fnu[] but expected f32[]",
        );
        assert_eq!(
            <ArrayType as DenseDifferentiableType<
                EagerContext<Array, ArrayOperation<Array>>,
            >>::extract_reverse_jacobian_block(
                &packed,
                1,
                0,
                &narrow_type,
                &narrow_type,
            )
            .unwrap_err()
            .to_string(),
            "batched derivative output has per-item type f8e8m0fnu[] but expected f32[]",
        );

        let output_type = ArrayType::new(F64, Shape::new(vec![Dimension::Static(2)]));
        let input_type = ArrayType::new(F32, Shape::new(vec![Dimension::Static(3)]));
        let wrong_block_type = ArrayType::new(F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        assert_eq!(
            <ArrayType as DenseDifferentiableType<
                EagerContext<Array, ArrayOperation<Array>>,
            >>::validate_hessian_block_type(
                &wrong_block_type,
                &output_type,
                &ArrayType::scalar(F32),
                &input_type,
            )
            .unwrap_err()
            .to_string(),
            "derivative block has type f64[2, 3] but expected f32[2, 3]",
        );
    }

    #[test]
    fn test_array_ir_type_coordinate_space_dimension() {
        let transform = DerivativeTransform::JacobianReverse;
        let role = DifferentiationParameterRole::Output;
        let path = ParameterPath::root().field("weights").index(1);
        let array = ArrayIrType::Array(ArrayType::new_static(F32, [2, 3]));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_space_dimension(
                &array, transform, role, &path,
            ),
            Ok(6),
        );

        // Non-array leaves retain the transform, role, and parameter path in their diagnostics.
        let dimension = ArrayIrType::Dimension(DimensionValue::constant(3).unwrap().r#type().into_owned());
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_space_dimension(
                &dimension, transform, role, &path,
            ),
            Err(DifferentiationError::NonFiniteCoordinateSpace {
                transform,
                role,
                path: "$.weights[1]".to_string(),
                r#type: dimension.to_string(),
            }),
        );
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(F32)));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_space_dimension(
                &reference, transform, role, &path,
            ),
            Err(DifferentiationError::NonFiniteCoordinateSpace {
                transform,
                role,
                path: "$.weights[1]".to_string(),
                r#type: reference.to_string(),
            }),
        );
    }

    #[test]
    fn test_array_ir_type_coordinate_basis() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let coordinate_type = ArrayType::new_static(F32, [2]);
        let value_type = coordinate_type
            .clone()
            .with_data_type(F64)
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let packed_type = value_type.with_inserted_dimension(0, Dimension::Static(4)).unwrap();
        let basis = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_basis(
            &ArrayIrEagerContext::new(),
            &ArrayIrType::Array(coordinate_type),
            &ArrayIrType::Array(value_type.clone()),
            1,
            4,
        )
        .unwrap();
        assert_eq!(basis.batch_axis(), BatchAxis::new(0));
        assert_eq!(basis.unbatched_type(), ArrayIrType::Array(value_type));
        assert_eq!(
            basis.value(),
            &ArrayIrValue::Array(
                Array::from_elements(packed_type, &[0f64, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            ),
        );
    }

    #[test]
    fn test_array_ir_type_coordinate_basis_rejects_non_array_types() {
        let context = ArrayIrEagerContext::new();
        let array = ArrayIrType::Array(ArrayType::scalar(F32));
        let dimension = ArrayIrType::Dimension(DimensionValue::constant(3).unwrap().r#type().into_owned());
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(F32)));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_basis(
                &context, &dimension, &array, 0, 1,
            ),
            Err(TypeError::invalid("dense derivatives require array leaves but got a leaf of type dimension<3>").into()),
        );
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::coordinate_basis(
                &context, &array, &reference, 0, 1,
            ),
            Err(TypeError::invalid("dense derivatives require array leaves but got a leaf of type ref<f32[]>").into()),
        );
    }

    #[test]
    fn test_array_ir_type_replicated() {
        // A retained reference is shared by identity across directions even though it has no coordinate basis.
        let value = ArrayIrValue::Reference(ArrayReference::new(Array::scalar(2f32).unwrap()));
        let packed = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(value.clone());
        assert_eq!(packed.batch_axis(), BatchAxis::replicated());
        assert_eq!(packed.value(), &value);
    }

    #[test]
    fn test_array_ir_type_replay_derivative_region() {
        type ArrayIrTracingContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

        let dimension = DimensionValue::constant(3).unwrap();
        let (_, program) = ArrayIrTracingContext::trace(
            |inputs: Vec<Tracer<ArrayIrTracingContext>>| {
                let value = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let residual = ValueProjection::<ArrayType>::into_projected(inputs[1].clone())?;
                let extent = inputs[2].to_scalar()?.convert_element_type(F32)?;
                let extent = ValueProjection::<ArrayType>::into_projected(extent)?;
                Ok(vec![value.mul(&residual)?.add(&extent)?.into_value(), inputs[2].clone()])
            },
            vec![
                ArrayIrType::Array(ArrayType::new_static(F32, [3])),
                ArrayIrType::Array(ArrayType::scalar(F32)),
                ArrayIrType::Dimension(dimension.r#type().into_owned()),
            ],
        )
        .unwrap();
        let mapped = ArrayIrBatch::new(
            ArrayIrValue::Array(Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()),
            BatchAxis::new(0),
        )
        .unwrap();
        let residual = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(ArrayIrValue::Array(
            Array::scalar(10f32).unwrap(),
        ));
        let extent = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(
            ArrayIrValue::Dimension(dimension.clone()),
        );
        let outputs = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replay_derivative_region(
            &ArrayIrEagerContext::new(),
            program.entry_region_ref(),
            2,
            vec![mapped, residual, extent],
        )
        .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].batch_axis(), BatchAxis::new(0));
        assert_eq!(
            outputs[0].value(),
            &ArrayIrValue::Array(Array::matrix(2, 3, vec![13f32, 23.0, 33.0, 43.0, 53.0, 63.0]).unwrap()),
        );
        assert_eq!(outputs[1].batch_axis(), BatchAxis::replicated());
        assert_eq!(outputs[1].value(), &ArrayIrValue::Dimension(dimension));
    }

    #[test]
    fn test_array_ir_type_validate_hessian_block_type() {
        let output = ArrayIrType::Array(ArrayType::new_static(F64, [2]));
        let first_input = ArrayIrType::Array(ArrayType::new_static(F32, [3]));
        let second_input = ArrayIrType::Array(ArrayType::new_static(F32, [4]));
        let block = ArrayIrType::Array(ArrayType::new_static(F32, [2, 3, 4]));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::validate_hessian_block_type(
                &block,
                &output,
                &first_input,
                &second_input,
            ),
            Ok(()),
        );
        let wrong_block = ArrayIrType::Array(ArrayType::new_static(F64, [2, 3, 4]));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::validate_hessian_block_type(
                &wrong_block,
                &output,
                &first_input,
                &second_input,
            ),
            Err(TypeError::invalid("derivative block has type f64[2, 3, 4] but expected f32[2, 3, 4]").into()),
        );
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(F32)));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::validate_hessian_block_type(
                &reference,
                &output,
                &first_input,
                &second_input,
            ),
            Err(TypeError::invalid("dense derivatives require array leaves but got a leaf of type ref<f32[]>").into()),
        );
    }

    #[test]
    fn test_array_ir_type_extract_forward_jacobian_block() {
        // The direction axis is physical axis 1, and directions 1 and 2 form the requested input's columns.
        let packed = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::matrix(3, 4, vec![90f32, 1.0, 2.0, 99.0, 80.0, 3.0, 4.0, 88.0, 70.0, 5.0, 6.0, 77.0]).unwrap(),
            ),
            BatchAxis::new(1),
        )
        .unwrap();
        let input_type = ArrayIrType::Array(ArrayType::new_static(F32, [2]));
        let output_type = ArrayIrType::Array(ArrayType::new_static(F32, [3]));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::extract_forward_jacobian_block(
                &packed,
                4,
                1,
                &input_type,
                &output_type,
            ),
            Ok(ArrayIrValue::Array(Array::matrix(3, 2, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap())),
        );

        // A direction-independent output must be expanded before its coordinates are unpacked.
        let replicated = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(
            ArrayIrValue::Array(Array::vector(vec![7f32, 8.0, 9.0]).unwrap()),
        );
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::extract_forward_jacobian_block(
                &replicated,
                2,
                0,
                &input_type,
                &output_type,
            ),
            Ok(ArrayIrValue::Array(Array::matrix(3, 2, vec![7f32, 7.0, 8.0, 8.0, 9.0, 9.0]).unwrap())),
        );
        let dimension = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        );
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::extract_forward_jacobian_block(
                &dimension,
                2,
                0,
                &input_type,
                &output_type,
            ),
            Err(TypeError::invalid("expected array type but got dimension type").into()),
        );
    }

    #[test]
    fn test_array_ir_type_extract_reverse_jacobian_block() {
        // Reverse replay packs output-coordinate rows, whose order survives projection of the non-leading axis.
        let packed = ArrayIrBatch::new(
            ArrayIrValue::Array(
                Array::matrix(3, 4, vec![90f32, 1.0, 2.0, 99.0, 80.0, 3.0, 4.0, 88.0, 70.0, 5.0, 6.0, 77.0]).unwrap(),
            ),
            BatchAxis::new(1),
        )
        .unwrap();
        let output_type = ArrayIrType::Array(ArrayType::new_static(F32, [2]));
        let input_type = ArrayIrType::Array(ArrayType::new_static(F32, [3]));
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::extract_reverse_jacobian_block(
                &packed,
                4,
                1,
                &output_type,
                &input_type,
            ),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![1f32, 3.0, 5.0, 2.0, 4.0, 6.0]).unwrap())),
        );
        let replicated = <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::replicated(
            ArrayIrValue::Array(Array::vector(vec![7f32, 8.0, 9.0]).unwrap()),
        );
        assert_eq!(
            <ArrayIrType as DenseDifferentiableType<ArrayIrEagerContext>>::extract_reverse_jacobian_block(
                &replicated,
                2,
                0,
                &output_type,
                &input_type,
            ),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![7f32, 8.0, 9.0, 7.0, 8.0, 9.0]).unwrap())),
        );
    }
}
