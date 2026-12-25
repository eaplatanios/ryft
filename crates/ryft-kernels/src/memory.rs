//! Kernel memory operations for scratch storage, masked access, window validity, and asynchronous copies.
//!
//! The canonical reference operations of `ryft-core` read and write whole reference views. Kernels additionally need
//! private scratch storage, access to selected elements of windows whose edge elements may be padding, and copies that
//! overlap with computation. This module provides these operations over the same canonical array types, reference
//! transforms, and reference effects as the portable reference operations, so the existing reference analyses apply to
//! them. Each operation has a canonical name constant (e.g., [`SCRATCH_OPERATION_NAME`]), and [`KernelMemoryError`]
//! reports the failures that are specific to kernel memory.
//!
//! # Scratch Storage
//!
//! [`ScratchOperation`] allocates storage scoped to the enclosing kernel region, with a static and addressable
//! canonical [`ArrayType`] and a minimum native alignment. The storage starts logically uninitialized, so a read
//! requires a preceding definite write to every selected element, even when a reference interpreter happens to
//! initialize it physically. Reference analysis prevents the allocation from escaping its region. Initialized scratch
//! uses the existing [`ReferenceNewOperation`](ryft_core::ReferenceNewOperation) instead.
//!
//! # Masked Access
//!
//! [`MaskedLoadOperation`], [`MaskedStoreOperation`], [`MaskedSwapOperation`], and [`MaskedAtomicAddUpdateOperation`]
//! access only the elements of a reference view that a Boolean mask selects. The mask has exactly the shape of the
//! selected referent, and every other array input has exactly its type, so broadcasting and padding must be explicit.
//! Inactive elements neither read nor modify storage. A load or swap returns an array whose inactive elements come from
//! its `other` input, whereas a store writes and an atomic additive update accumulates only into active elements. A
//! mask never authorizes an out-of-bounds reference view, because the view itself must be valid. Inside a kernel call,
//! the interpreter intersects each mask with the validity of the accessed window, so a masked access never touches
//! padding in a window with [`BoundaryPolicy::Masked`](crate::BoundaryPolicy::Masked). An unmasked read of a window
//! that includes padding fails with [`KernelMemoryError::UnmaskedWindowAccess`].
//!
//! # Window Validity
//!
//! [`WindowMaskOperation`] returns which elements of a selected reference view are valid for the current grid point,
//! without accessing its storage. Its output preserves the shape, memory placement, dimension sharding, reduced axes,
//! and manual variation of the selected referent view while clearing any physical layout and pending reduction state,
//! so it is directly usable as the canonical mask of a [`MaskedStoreOperation`] that initializes a masked window.
//!
//! # Asynchronous Copies
//!
//! [`AsyncCopyOperation`] starts copying one reference view into another and returns a completion token, which is a
//! scoped resource that only a [`WaitOperation`] in the same region may consume. The copy captures its source when it
//! is issued, and the wait publishes the destination, which becomes initialized only then. Until that wait, the source
//! may be read but not changed, and the destination may not be accessed.
//!
//! # Kernel Calls
//!
//! Scratch storage, window validity, and asynchronous copies depend on the kernel invocation that owns them (i.e., its
//! region scope, grid point, and pending copies). [`ScratchOperation`], [`WindowMaskOperation`],
//! [`AsyncCopyOperation`], and [`WaitOperation`] must therefore run inside a kernel call. Ordinary interpretation of
//! these operations fails with [`KernelMemoryError::RequiresKernelInvocation`], so partial evaluation keeps them
//! residual even when every input is known. Masked accesses have an ordinary eager interpretation over
//! [`ArrayReference`]s and follow the active [`ReferencePlacement`](ryft_core::ReferencePlacement).

use std::borrow::Cow;
use std::fmt::Display;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::macros::{check_count, check_types};
use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, deserialize_bounded_records,
};
use ryft_core::{
    Add, Array, ArrayAddressing, ArrayIrType, ArrayIrValue, ArrayReference, ArrayReferenceTransform, ArrayType,
    Context, DataType, DimensionVariable, Domain, EagerContext, EffectClasses, Effects, InterpretableOperation,
    InterpretationDriver, Operation, OperationFormatter, PartialEvaluationContext, PartialEvaluationDriver,
    PartialEvaluationValue, PartiallyEvaluatableOperation, ProgramError, ReferenceAccessDescriptor,
    ReferenceAccessMode, ReferenceAccessOperation, ReferenceEffect, ReferenceTransform, ReferenceType, RegionInterface,
    SerializedArrayType, ShardingDimension, Type, TypeError, TypeIdentityRenaming, Typed, infer_reference_view_type,
};

/// Errors encountered when declaring or accessing kernel memory.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelMemoryError {
    #[error("kernel operation `{operation}` accesses an invalid window element without a mask")]
    UnmaskedWindowAccess { operation: &'static str },

    #[error("kernel operation `{operation}` must run inside a kernel call")]
    RequiresKernelInvocation { operation: &'static str },

    #[error("`{SCRATCH_OPERATION_NAME}` alignment `{alignment}` must be a positive power of two")]
    InvalidAlignment { alignment: usize },

    #[error(transparent)]
    Program(#[from] ProgramError),
}

/// Defines the interpretation and partial evaluation rules for an operation that needs a running kernel.
macro_rules! impl_requires_kernel_invocation {
    // Only the enclosing kernel can supply the invocation state, even when all inputs are known.
    ($operation:ty $(,)?) => {
        impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for $operation {
            fn interpret<D: InterpretationDriver<C>>(
                &self,
                context: &C,
                driver: &D,
                inputs: &[C::Value],
            ) -> Result<Vec<C::Value>, ProgramError> {
                let _ = (context, driver, inputs);
                Err(ProgramError::custom(KernelMemoryError::RequiresKernelInvocation { operation: self.name() }))
            }
        }

        impl<C: Context<Type = ArrayIrType, Operation: From<$operation>>> PartiallyEvaluatableOperation<C>
            for $operation
        {
            fn partially_evaluate<D: PartialEvaluationDriver<C>>(
                &self,
                context: &PartialEvaluationContext<C>,
                driver: &D,
                inputs: &[PartialEvaluationValue<C::Value>],
            ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
                context.residualize(self.clone(), driver.region_programs(), inputs)
            }
        }
    };
}

/// Canonical operation name for [`ScratchOperation`].
pub const SCRATCH_OPERATION_NAME: &str = "scratch";

/// Allocates logically uninitialized storage scoped to the enclosing kernel region. Reads require a preceding definite
/// write to every selected element, because physical initialization by a reference interpreter does not establish
/// logical initialization. Reference analysis enforces the lifetime of the allocation and prevents it from escaping.
///
/// The canonical [`ArrayType`] of the referent carries its shape, layout, and memory placement. The alignment is a
/// minimum byte alignment required of native storage, which the abstract reference interpreter does not observe because
/// it exposes no physical addresses. Initialized scratch uses the existing
/// [`ReferenceNewOperation`](ryft_core::ReferenceNewOperation).
///
/// This operation must run inside a kernel call, because the enclosing region owns the allocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScratchOperation {
    /// Canonical type of the allocated array.
    referent: ArrayType,

    /// Required minimum native allocation alignment in bytes.
    alignment: usize,
}

impl ScratchOperation {
    /// Creates a scratch allocation with a static, addressable referent whose element data type is physical and an
    /// alignment that is a positive power of two.
    ///
    /// # Errors
    ///
    /// Returns [`KernelMemoryError::InvalidAlignment`] when `alignment` is not a positive power of two, and
    /// [`KernelMemoryError::Program`] when `referent` does not have a physical element data type or cannot be
    /// statically addressed.
    pub fn new(referent: ArrayType, alignment: usize) -> Result<Self, KernelMemoryError> {
        if !alignment.is_power_of_two() {
            return Err(KernelMemoryError::InvalidAlignment { alignment });
        }

        if matches!(referent.data_type(), DataType::Token | DataType::Zero) {
            return Err(KernelMemoryError::Program(
                TypeError::invalid(format!(
                    "`{}` referent element data type `{}` must be physical",
                    SCRATCH_OPERATION_NAME,
                    referent.data_type(),
                ))
                .into(),
            ));
        }

        ArrayAddressing::new(referent.clone())?;

        Ok(Self { referent, alignment })
    }

    /// Returns the canonical array type allocated by this operation.
    #[inline]
    pub fn referent(&self) -> &ArrayType {
        &self.referent
    }

    /// Returns the minimum native allocation alignment in bytes.
    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Encodes this [`ScratchOperation`] into its [`SerializedScratchOperation`] wire representation using `encoder`.
    #[inline]
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedScratchOperation, SerializationError> {
        Ok(SerializedScratchOperation { referent: self.referent.encode(encoder)?, alignment: self.alignment })
    }

    /// Reconstructs and validates a [`ScratchOperation`] from its [`SerializedScratchOperation`] wire representation
    /// using `decoder`.
    #[inline]
    pub(crate) fn decode(
        wire: SerializedScratchOperation,
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        let referent = ArrayType::decode(wire.referent, decoder)?;
        Self::new(referent, wire.alignment).map_err(|error| SerializationError::Program(ProgramError::custom(error)))
    }
}

impl Display for ScratchOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ScratchOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        SCRATCH_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        check_count!("input", input_types, 0, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        Ok(vec![ReferenceType::new(self.referent.clone()).into()])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    #[inline]
    fn rename_type_identities(&self, renaming: &TypeIdentityRenaming<DimensionVariable>) -> Result<Self, TypeError> {
        Ok(Self { referent: self.referent.rename_identities(renaming)?, alignment: self.alignment })
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?
            .bracketed(|operation| operation.field("alignment", self.alignment))
    }
}

impl ReferenceAccessOperation for ScratchOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        0
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        let _ = input_index;
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        let _ = transforms;
        Err(ProgramError::UnsupportedOperation {
            message: format!("`{}` cannot replace the reference transforms at input {}", self.name(), input_index),
        })
    }
}

impl_requires_kernel_invocation!(ScratchOperation);

/// Wire representation of [`ScratchOperation`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedScratchOperation {
    /// Serialized type of the allocated scratch referent.
    referent: SerializedArrayType,

    /// Minimum native allocation alignment in bytes.
    alignment: usize,
}

/// Canonical operation name for [`MaskedLoadOperation`].
pub const MASKED_LOAD_OPERATION_NAME: &str = "masked_load";

/// Loads the active elements of a reference and returns `other` for its inactive elements. The base inputs are
/// `(reference, mask, other)`, followed by the transform bindings. The Boolean mask has exactly the shape of the
/// selected referent, and `other` has exactly its type, so broadcasting and padding must be explicit. The reference
/// view itself must be valid, because a mask does not authorize an out-of-bounds reference view, and inactive elements
/// never access storage.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaskedLoadOperation {
    /// Transforms applied to the reference input.
    transforms: Vec<ArrayReferenceTransform>,
}

impl MaskedLoadOperation {
    /// Creates a [`MaskedLoadOperation`] for a whole reference.
    #[inline]
    pub const fn new() -> Self {
        Self { transforms: Vec::new() }
    }

    /// Returns this accessor with the provided transforms applied before the access.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns the transforms applied to the reference input.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }
}

impl Display for MaskedLoadOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for MaskedLoadOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        MASKED_LOAD_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let referent =
            validate_masked_types(input_types, region_interfaces, 3, 1, &self.transforms, ReferenceAccessMode::Read)?;
        Ok(vec![referent.into()])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
            )
            .unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An empty transform path accesses the complete referent, so it renders as just the operation name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.transforms.is_empty() {
            return Ok(());
        }
        operation.bracketed(|operation| operation.list("transforms", &self.transforms))
    }
}

impl ReferenceAccessOperation for MaskedLoadOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        3
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            ReferenceAccessDescriptor::new(
                &self.transforms,
                3..3 + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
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
    for MaskedLoadOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);
        let expected_referent = validate_masked_types(
            &inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(),
            &[],
            3,
            1,
            &self.transforms,
            ReferenceAccessMode::Read,
        )?;

        let [ArrayIrValue::Reference(reference), ArrayIrValue::Array(mask), ArrayIrValue::Array(other)] = &inputs[..3]
        else {
            unreachable!()
        };

        let reference = reference.with_transforms(&self.transforms, &inputs[3..])?;
        let output = interpret_masked_memory(&reference, mask, None, Some(other), &expected_referent)?;

        Ok(output.into_iter().map(ArrayIrValue::Array).collect())
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<MaskedLoadOperation>>> PartiallyEvaluatableOperation<C>
    for MaskedLoadOperation
{
}

/// Canonical operation name for [`MaskedStoreOperation`].
pub const MASKED_STORE_OPERATION_NAME: &str = "masked_store";

/// Writes the active elements of a reference, preserving every inactive element. The base inputs are
/// `(reference, value, mask)`, followed by the transform bindings. The Boolean mask has exactly the shape of the
/// selected referent, and `value` has exactly its type, so broadcasting and padding must be explicit. The reference
/// view itself must be valid, because a mask does not authorize an out-of-bounds reference view, and inactive elements
/// never access storage.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaskedStoreOperation {
    /// Transforms applied to the reference input.
    transforms: Vec<ArrayReferenceTransform>,
}

impl MaskedStoreOperation {
    /// Creates a [`MaskedStoreOperation`] for a whole reference.
    #[inline]
    pub const fn new() -> Self {
        Self { transforms: Vec::new() }
    }

    /// Returns this accessor with the provided transforms applied before the access.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns the transforms applied to the reference input.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }
}

impl Display for MaskedStoreOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for MaskedStoreOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        MASKED_STORE_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        validate_masked_types(input_types, region_interfaces, 3, 2, &self.transforms, ReferenceAccessMode::Write)?;
        Ok(vec![])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write }],
            )
            .unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An empty transform path accesses the complete referent, so it renders as just the operation name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.transforms.is_empty() {
            return Ok(());
        }
        operation.bracketed(|operation| operation.list("transforms", &self.transforms))
    }
}

impl ReferenceAccessOperation for MaskedStoreOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        3
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            ReferenceAccessDescriptor::new(
                &self.transforms,
                3..3 + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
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
    for MaskedStoreOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);
        let expected_referent = validate_masked_types(
            &inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(),
            &[],
            3,
            2,
            &self.transforms,
            ReferenceAccessMode::Write,
        )?;

        let [ArrayIrValue::Reference(reference), ArrayIrValue::Array(value), ArrayIrValue::Array(mask)] = &inputs[..3]
        else {
            unreachable!()
        };

        let reference = reference.with_transforms(&self.transforms, &inputs[3..])?;
        let output = interpret_masked_memory(&reference, mask, Some(value), None, &expected_referent)?;

        Ok(output.into_iter().map(ArrayIrValue::Array).collect())
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<MaskedStoreOperation>>> PartiallyEvaluatableOperation<C>
    for MaskedStoreOperation
{
}

/// Canonical operation name for [`MaskedSwapOperation`].
pub const MASKED_SWAP_OPERATION_NAME: &str = "masked_swap";

/// Replaces the active elements of a reference and returns their old values, using `other` for its inactive elements.
/// The base inputs are `(reference, value, mask, other)`, followed by the transform bindings. The Boolean mask has
/// exactly the shape of the selected referent, and `value` and `other` have exactly its type, so broadcasting and
/// padding must be explicit. The reference view itself must be valid, because a mask does not authorize an
/// out-of-bounds reference view, and inactive elements never access storage.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaskedSwapOperation {
    /// Transforms applied to the reference input.
    transforms: Vec<ArrayReferenceTransform>,
}

impl MaskedSwapOperation {
    /// Creates a [`MaskedSwapOperation`] for the whole reference.
    #[inline]
    pub const fn new() -> Self {
        Self { transforms: Vec::new() }
    }

    /// Returns this accessor with the provided transforms applied before the access.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns the transforms applied to the reference input.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }
}

impl Display for MaskedSwapOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for MaskedSwapOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        MASKED_SWAP_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let referent = validate_masked_types(
            input_types,
            region_interfaces,
            4,
            2,
            &self.transforms,
            ReferenceAccessMode::ReadWrite,
        )?;
        Ok(vec![referent.into()])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite }],
            )
            .unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An empty transform path accesses the complete referent, so it renders as just the operation name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.transforms.is_empty() {
            return Ok(());
        }
        operation.bracketed(|operation| operation.list("transforms", &self.transforms))
    }
}

impl ReferenceAccessOperation for MaskedSwapOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        4
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            ReferenceAccessDescriptor::new(
                &self.transforms,
                4..4 + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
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
    for MaskedSwapOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);
        let expected_referent = validate_masked_types(
            &inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(),
            &[],
            4,
            2,
            &self.transforms,
            ReferenceAccessMode::ReadWrite,
        )?;

        let [
            ArrayIrValue::Reference(reference),
            ArrayIrValue::Array(value),
            ArrayIrValue::Array(mask),
            ArrayIrValue::Array(other),
        ] = &inputs[..4]
        else {
            unreachable!()
        };

        let reference = reference.with_transforms(&self.transforms, &inputs[4..])?;
        let output = interpret_masked_memory(&reference, mask, Some(value), Some(other), &expected_referent)?;

        Ok(output.into_iter().map(ArrayIrValue::Array).collect())
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<MaskedSwapOperation>>> PartiallyEvaluatableOperation<C>
    for MaskedSwapOperation
{
}

/// Canonical operation name for [`MaskedAtomicAddUpdateOperation`].
pub const MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME: &str = "masked_atomic_add_update";

/// Atomically adds the active elements of `value` into a reference, preserving every inactive element. The base inputs
/// are `(reference, value, mask)`, followed by the transform bindings. The Boolean mask has exactly the shape of the
/// selected referent, and `value` has exactly its type, so broadcasting and padding must be explicit. The selected
/// referent must have a numeric element data type and cannot carry non-sum pending reductions. Each active scalar
/// update occurs atomically without tearing under the same ordering and device scope contract as
/// [`ReferenceAtomicAddUpdateOperation`](ryft_core::ReferenceAtomicAddUpdateOperation), while inactive elements never
/// access storage. The reference view itself must be valid, because a mask does not authorize an out-of-bounds
/// reference view.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaskedAtomicAddUpdateOperation {
    /// Transforms applied to the reference input.
    transforms: Vec<ArrayReferenceTransform>,
}

impl MaskedAtomicAddUpdateOperation {
    /// Creates a [`MaskedAtomicAddUpdateOperation`] for the whole reference.
    #[inline]
    pub const fn new() -> Self {
        Self { transforms: Vec::new() }
    }

    /// Returns this accessor with the provided transforms applied before the access.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns the transforms applied to the reference input.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }
}

impl Display for MaskedAtomicAddUpdateOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for MaskedAtomicAddUpdateOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let referent = validate_masked_types(
            input_types,
            region_interfaces,
            3,
            2,
            &self.transforms,
            ReferenceAccessMode::AtomicAccumulate,
        )?;
        check_types!(@numeric, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME, [referent.data_type()]);
        check_types!(@sum_unreduced, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME, [&referent]);
        Ok(vec![])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::AtomicAccumulate }],
            )
            .unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An empty transform path accesses the complete referent, so it renders as just the operation name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.transforms.is_empty() {
            return Ok(());
        }
        operation.bracketed(|operation| operation.list("transforms", &self.transforms))
    }
}

impl ReferenceAccessOperation for MaskedAtomicAddUpdateOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        3
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        (input_index == 0).then(|| {
            ReferenceAccessDescriptor::new(
                &self.transforms,
                3..3 + self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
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
    for MaskedAtomicAddUpdateOperation
{
    fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, O>>>(
        &self,
        context: &EagerContext<ArrayIrValue<Array>, O>,
        driver: &D,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
        let _ = (context, driver);
        self.infer_output_types(&inputs.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>(), &[])?;

        let [ArrayIrValue::Reference(reference), ArrayIrValue::Array(value), ArrayIrValue::Array(mask)] = &inputs[..3]
        else {
            unreachable!()
        };

        let reference = reference.with_transforms(&self.transforms, &inputs[3..])?;
        masked_atomic_add(&reference, value, &mask.elements::<bool>()?)?;

        Ok(vec![])
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<MaskedAtomicAddUpdateOperation>>> PartiallyEvaluatableOperation<C>
    for MaskedAtomicAddUpdateOperation
{
}

/// Canonical operation name for [`WindowMaskOperation`].
pub const WINDOW_MASK_OPERATION_NAME: &str = "window_mask";

/// Returns which elements of a selected reference view are valid for the current grid point. The base input is an array
/// reference, followed by the dynamic index bindings of [`Self::transforms`]. The selected referent view must have a
/// physical element data type and a static shape, and the output is a dense Boolean array with the shape, memory
/// placement, dimension sharding, reduced axes, and manual variation of that selected referent view, without any
/// pending reduction state, which is true exactly at the valid elements. A parameter window with
/// [`BoundaryPolicy::Masked`](crate::BoundaryPolicy::Masked) is a fixed size tile whose elements beyond the edge of the
/// full array are invalid padding at edge grid points, so its mask is `false` at those elements. Every element of every
/// other reference (e.g., an in-bounds parameter window or scratch storage) is valid, so its mask is `true` everywhere.
///
/// This operation reads and writes no storage, so it declares no reference effects and its reference input is not a
/// reference access. It is therefore legal before anything is written to a write-only output, it never conflicts with a
/// pending [`AsyncCopyOperation`], and it is not an unmasked access of a padded window. Its output is the canonical
/// mask of a [`MaskedStoreOperation`] that initializes a whole masked window, which is the Triton idiom
/// `tl.store(pointer, value, mask=in_bounds_mask)`. The [initialization analysis](crate::initialization) credits such a
/// store as a definite write of the whole reference. This operation must run inside a kernel call because window
/// validity depends on the grid point.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowMaskOperation {
    /// Ordered selections applied to the reference input before computing window validity.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    transforms: Vec<ArrayReferenceTransform>,
}

impl WindowMaskOperation {
    /// Creates a window validity query for the whole reference.
    pub const fn new() -> Self {
        Self { transforms: Vec::new() }
    }

    /// Returns this operation with the provided transforms applied before computing window validity.
    #[inline]
    pub fn with_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.transforms = transforms;
        self
    }

    /// Returns the transforms applied to the reference input before computing window validity.
    #[inline]
    pub fn transforms(&self) -> &[ArrayReferenceTransform] {
        &self.transforms
    }
}

impl Display for WindowMaskOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for WindowMaskOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        WINDOW_MASK_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let binding_count = self.transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

        check_count!("input", input_types, 1 + binding_count, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);

        let ArrayIrType::Reference(reference) = &input_types[0] else {
            return Err(TypeError::invalid(format!(
                "`{}` input type `{}` must be an array reference",
                WINDOW_MASK_OPERATION_NAME, input_types[0],
            )));
        };

        if matches!(reference.referent().data_type(), DataType::Token | DataType::Zero) {
            return Err(TypeError::invalid(format!(
                "`{}` referent element data type `{}` must be physical",
                WINDOW_MASK_OPERATION_NAME,
                reference.referent().data_type(),
            )));
        }

        let referent = infer_reference_view_type(
            reference.referent(),
            &self.transforms,
            &input_types[1..].iter().collect::<Vec<_>>(),
            ReferenceAccessMode::Read,
        )?;

        if referent.static_shape().is_none() {
            return Err(TypeError::invalid(format!(
                "`{WINDOW_MASK_OPERATION_NAME}` referent type `{referent}` must have a static shape",
            )));
        }

        let sharding = referent
            .sharding()
            .map(|sharding| sharding.clone().with_unreduced_axes(Vec::<String>::new()))
            .transpose()
            .map_err(|error| TypeError::invalid(error.to_string()))?;

        let output_type = ArrayType::new(DataType::Boolean, referent.shape().clone())
            .with_memory(referent.memory())
            .with_sharding(sharding)
            .map_err(|error| TypeError::invalid(error.to_string()))?;

        Ok(vec![output_type.into()])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An empty transform path queries the complete referent, so it renders as just the operation name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.transforms.is_empty() {
            return Ok(());
        }
        operation.bracketed(|operation| operation.list("transforms", &self.transforms))
    }
}

impl ReferenceAccessOperation for WindowMaskOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        1
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        // The reference input selects the reference whose validity is returned, but no storage is accessed through it.
        let _ = input_index;
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        let _ = transforms;
        Err(ProgramError::UnsupportedOperation {
            message: format!("`{}` cannot replace the reference transforms at input {}", self.name(), input_index),
        })
    }
}

impl_requires_kernel_invocation!(WindowMaskOperation);

/// Canonical operation name for [`AsyncCopyOperation`].
pub const ASYNC_COPY_OPERATION_NAME: &str = "async_copy";

/// Starts copying the selected elements of the first reference into the second reference. Shapes, element types, and
/// sharding must match exactly, while canonical layouts and memory placement may differ. The returned scalar token
/// reference is a scoped completion resource, which only a [`WaitOperation`] in the same region as this operation may
/// consume. The source transform bindings trail the two references, followed by the destination transform bindings.
///
/// Until that wait, the source may be read but not changed, and the destination may not be accessed. The destination
/// becomes initialized only after the wait. Qualification rejects overlapping source and destination selections,
/// conflicting pending copies, escaped tokens, and exits with outstanding copies. Target compilers decide which memory
/// placements support asynchronous transfer, and the reference interpreter preserves these ordering rules.
///
/// This operation must run inside a kernel call, which tracks pending copies and their reference reservations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AsyncCopyOperation {
    /// Ordered selections applied to the source reference.
    source_transforms: Vec<ArrayReferenceTransform>,

    /// Ordered selections applied to the destination reference.
    destination_transforms: Vec<ArrayReferenceTransform>,
}

impl AsyncCopyOperation {
    /// Creates a copy between whole references.
    pub const fn new() -> Self {
        Self { source_transforms: Vec::new(), destination_transforms: Vec::new() }
    }

    /// Returns this accessor with the provided transforms applied to the source reference.
    #[inline]
    pub fn with_source_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.source_transforms = transforms;
        self
    }

    /// Returns this accessor with the provided transforms applied to the destination reference.
    #[inline]
    pub fn with_destination_transforms(mut self, transforms: Vec<ArrayReferenceTransform>) -> Self {
        self.destination_transforms = transforms;
        self
    }

    /// Returns the transforms applied to the source reference.
    #[inline]
    pub fn source_transforms(&self) -> &[ArrayReferenceTransform] {
        &self.source_transforms
    }

    /// Returns the transforms applied to the destination reference.
    #[inline]
    pub fn destination_transforms(&self) -> &[ArrayReferenceTransform] {
        &self.destination_transforms
    }
}

impl Display for AsyncCopyOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for AsyncCopyOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        ASYNC_COPY_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let source_count = self.source_transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();
        let destination_count =
            self.destination_transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

        check_count!("input", input_types, 2 + source_count + destination_count, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);

        let source = <&ReferenceType<ArrayType>>::try_from(&input_types[0])?;
        let destination = <&ReferenceType<ArrayType>>::try_from(&input_types[1])?;

        let source = infer_reference_view_type(
            source.referent(),
            &self.source_transforms,
            &input_types[2..2 + source_count].iter().collect::<Vec<_>>(),
            ReferenceAccessMode::Read,
        )?;

        let destination = infer_reference_view_type(
            destination.referent(),
            &self.destination_transforms,
            &input_types[2 + source_count..].iter().collect::<Vec<_>>(),
            ReferenceAccessMode::Write,
        )?;

        match source.data_type() {
            DataType::Token => {
                return Err(TypeError::invalid(format!("`{ASYNC_COPY_OPERATION_NAME}` cannot copy effect tokens")));
            }
            DataType::Zero => {
                return Err(TypeError::invalid(format!("`{ASYNC_COPY_OPERATION_NAME}` cannot copy structural zeros")));
            }
            _ => {}
        }

        if source.data_type() != destination.data_type()
            || source.shape() != destination.shape()
            || source.sharding() != destination.sharding()
        {
            return Err(TypeError::invalid(format!(
                "`{ASYNC_COPY_OPERATION_NAME}` source type `{source}` and destination type `{destination}` must have \
                 identical shapes, element types, and sharding",
            )));
        }

        Ok(vec![ReferenceType::new(ArrayType::scalar(DataType::Token)).into()])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
            )
            .unwrap()
        });

        Cow::Borrowed(&EFFECTS)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // Like the portable reference accesses, empty paths are omitted so that a copy between whole references renders
        // as just its name.
        let operation = OperationFormatter::new(formatter, indentation, self.name())?;
        if self.source_transforms.is_empty() && self.destination_transforms.is_empty() {
            return Ok(());
        }

        operation.bracketed(|operation| {
            if !self.source_transforms.is_empty() {
                operation.list("source_transforms", &self.source_transforms)?;
            }

            if !self.destination_transforms.is_empty() {
                operation.list("destination_transforms", &self.destination_transforms)?;
            }
            Ok(())
        })
    }
}

impl ReferenceAccessOperation for AsyncCopyOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        2
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        let source_end = 2 + self.source_transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

        match input_index {
            0 => Some(ReferenceAccessDescriptor::new(&self.source_transforms, 2..source_end)),
            1 => Some(ReferenceAccessDescriptor::new(
                &self.destination_transforms,
                source_end
                    ..source_end
                        + self.destination_transforms.iter().map(|transform| transform.binding_count()).sum::<usize>(),
            )),
            _ => None,
        }
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        match input_index {
            0 => Ok(self.clone().with_source_transforms(transforms)),
            1 => Ok(self.clone().with_destination_transforms(transforms)),
            _ => Err(ProgramError::InvalidArgument {
                message: format!("`{}` has no reference access at input {}", self.name(), input_index),
            }),
        }
    }
}

impl_requires_kernel_invocation!(AsyncCopyOperation);

/// Canonical operation name for [`WaitOperation`].
pub const WAIT_OPERATION_NAME: &str = "wait";

/// Completes an [`AsyncCopyOperation`] and consumes its token reference. The source reservation is released, and the
/// copied elements of the destination become initialized. The token must originate from an unmatched copy in this same
/// region, because a reference with the token type that ordinary allocation creates does not establish a pending copy.
/// This operation must run inside a kernel call so it can resolve the token against that invocation's pending copies.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WaitOperation;

impl WaitOperation {
    /// Creates a new [`WaitOperation`].
    pub const fn new() -> Self {
        Self
    }
}

impl Display for WaitOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for WaitOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        WAIT_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        let expected = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        if input_types[0] != expected {
            return Err(TypeError::invalid(format!(
                "`{}` input type `{}` must be `{}`",
                WAIT_OPERATION_NAME, input_types[0], expected,
            )));
        }

        Ok(vec![])
    }

    fn effects(&self) -> Cow<'_, Effects> {
        static EFFECTS: LazyLock<Effects> = LazyLock::new(|| {
            Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }],
            )
            .unwrap()
        });
        Cow::Borrowed(&EFFECTS)
    }
}

impl ReferenceAccessOperation for WaitOperation {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        1
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        // The consumed token is accessed as a whole reference, so it has no transforms and no bindings.
        (input_index == 0).then(|| ReferenceAccessDescriptor::new(&[], 1..1))
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        if input_index == 0 && transforms.is_empty() {
            return Ok(*self);
        }
        Err(ProgramError::UnsupportedOperation {
            message: format!("`{}` cannot replace the reference transforms at input {}", self.name(), input_index),
        })
    }
}

impl_requires_kernel_invocation!(WaitOperation);

/// Validates that the selected referent has a physical element data type, that the mask is a Boolean array with the
/// shape, memory placement, and compatible sharding of the selected referent, and that every value input has the exact
/// referent type without implicit broadcasting or padding.
fn validate_masked_types(
    input_types: &[ArrayIrType],
    region_interfaces: &[RegionInterface<ArrayIrType>],
    input_count: usize,
    mask_index: usize,
    transforms: &[ArrayReferenceTransform],
    mode: ReferenceAccessMode,
) -> Result<ArrayType, TypeError> {
    let binding_count = transforms.iter().map(|transform| transform.binding_count()).sum::<usize>();

    check_count!("input", input_types, input_count + binding_count, TypeError);
    check_count!("region", region_interfaces, 0, TypeError);

    let reference = <&ReferenceType<ArrayType>>::try_from(&input_types[0])?;
    if matches!(reference.referent().data_type(), DataType::Token | DataType::Zero) {
        return Err(TypeError::invalid(format!(
            "masked memory referent element data type `{}` must be physical",
            reference.referent().data_type(),
        )));
    }

    let referent = infer_reference_view_type(
        reference.referent(),
        transforms,
        &input_types[input_count..].iter().collect::<Vec<_>>(),
        mode,
    )?;

    for (index, r#type) in input_types[..input_count].iter().enumerate().skip(1) {
        let array = <&ArrayType>::try_from(r#type)?;
        if index == mask_index {
            if array.data_type() != DataType::Boolean || array.shape() != referent.shape() {
                return Err(TypeError::invalid(format!(
                    "masked memory mask type `{}` must be Boolean with referent shape `{}`",
                    array,
                    referent.shape(),
                )));
            }

            if array.memory() != referent.memory() {
                return Err(TypeError::invalid(format!(
                    "masked memory mask type `{array}` and referent type `{referent}` must share one memory space",
                )));
            }

            if !array.unreduced_axes().is_empty() {
                return Err(TypeError::invalid(format!(
                    "masked memory mask type `{array}` must not carry unreduced state",
                )));
            }

            if let Some(mask_sharding) = array.sharding() {
                if let Some(referent_sharding) = referent.sharding()
                    && mask_sharding.mesh() != referent_sharding.mesh()
                {
                    return Err(TypeError::invalid(format!(
                        "masked memory mask type `{array}` and referent type `{referent}` must use the same mesh",
                    )));
                }

                for axis in mask_sharding.varying_manual_axes() {
                    if referent.unreduced_axes().contains(axis) || referent.reduced_axes().contains(axis) {
                        return Err(TypeError::invalid(format!(
                            "masked memory mask type `{array}` must be invariant over referent reduction axis `{axis}`",
                        )));
                    }

                    if !referent.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains(axis)) {
                        return Err(TypeError::invalid(format!(
                            "masked memory mask type `{array}` varies over manual axis `{axis}` that referent type \
                             `{referent}` does not vary over",
                        )));
                    }
                }
            }

            if (0..referent.rank()).any(|axis| {
                array.sharding().map_or(&ShardingDimension::Replicated, |sharding| &sharding.dimensions()[axis])
                    != referent
                        .sharding()
                        .map_or(&ShardingDimension::Replicated, |sharding| &sharding.dimensions()[axis])
            }) {
                return Err(TypeError::invalid(format!(
                    "masked memory mask type `{array}` and referent type `{referent}` must have matching dimension \
                     shardings",
                )));
            }

            if array.sharding().is_some() && referent.sharding().is_none() {
                return Err(TypeError::invalid(format!(
                    "masked memory mask type `{array}` cannot be sharded when referent type `{referent}` is unsharded",
                )));
            }
        } else if array != &referent {
            return Err(TypeError::invalid(format!(
                "masked memory input `{index}` type `{array}` must exactly match referent type `{referent}`",
            )));
        }
    }

    Ok(referent)
}

/// Atomically adds the active elements of an update with the selected referent type. A tile on the edge of a masked
/// parameter window uses the same operation with the window's validity mask.
pub(crate) fn masked_atomic_add(
    reference: &ArrayReference<Array>,
    value: &Array,
    mask: &[bool],
) -> Result<(), ProgramError> {
    if !mask.iter().any(|&active| active) {
        return Ok(());
    }

    let view_referent = reference.r#type().referent().clone();
    let updated = Array::from_logical_bytes(view_referent.clone(), &value.logical_bytes())?;
    if mask.iter().all(|&active| active) {
        return reference.add_update(&updated);
    }

    let width = ArrayAddressing::element_byte_width_for_data_type(view_referent.data_type());
    reference.update(|current| {
        let sum_bytes = current.add(&updated)?.logical_bytes();
        let mut blended = current.logical_bytes();

        for (element, &active) in mask.iter().enumerate() {
            if active {
                let range = element * width..(element + 1) * width;
                blended[range.clone()].copy_from_slice(&sum_bytes[range]);
            }
        }

        Ok((Array::from_logical_bytes(view_referent, &blended)?, ()))
    })
}

/// Interprets a masked load, store, or swap over one resolved reference view. When every mask element is inactive,
/// `reference` is not accessed at all, so a completely inactive access never touches frozen or uninitialized storage.
/// When at least one mask element is active, the selected view is read or written as a whole view in a single
/// transaction and blended elementwise in logical byte order, returning an [`Array`] typed with `output_type` so manual
/// variation inferred from dynamic transform indices is preserved.
///
/// The two optional arrays select the kind of access. A `replacement` makes the access write its active elements, and
/// an `other` value makes the access return a result whose inactive elements come from `other`. A load therefore passes
/// only `other`, a store passes only `replacement`, and a swap passes both. The caller has validated all input types.
fn interpret_masked_memory(
    reference: &ArrayReference<Array>,
    mask: &Array,
    replacement: Option<&Array>,
    other: Option<&Array>,
    output_type: &ArrayType,
) -> Result<Option<Array>, ProgramError> {
    let masks = mask.elements::<bool>()?;
    if !masks.iter().any(|&active| active) {
        return other
            .map(|other| Array::from_logical_bytes(output_type.clone(), &other.logical_bytes()))
            .transpose();
    }

    let view_referent = reference.r#type().referent().clone();
    let width = ArrayAddressing::element_byte_width_for_data_type(view_referent.data_type());
    let all_active = masks.iter().all(|&active| active);

    let current = match (replacement, other.is_some(), all_active) {
        (None, _, _) => Some(reference.read()?.logical_bytes()),
        (Some(replacement), true, true) => {
            let updated = Array::from_logical_bytes(view_referent, &replacement.logical_bytes())?;
            Some(reference.swap(updated)?.logical_bytes())
        }
        (Some(replacement), false, true) => {
            let updated = Array::from_logical_bytes(view_referent, &replacement.logical_bytes())?;
            reference.write(updated)?;
            None
        }
        (Some(replacement), _, false) => Some(reference.update(|current| {
            let previous = current.logical_bytes();

            let mut blended = previous.clone();
            let replacement_bytes = replacement.logical_bytes();

            for (element, &active) in masks.iter().enumerate() {
                if active {
                    let range = element * width..(element + 1) * width;
                    blended[range.clone()].copy_from_slice(&replacement_bytes[range]);
                }
            }

            Ok((Array::from_logical_bytes(view_referent, &blended)?, previous))
        })?),
    };

    let Some(other) = other else {
        return Ok(None);
    };

    let current = current.unwrap();
    let mut output_bytes = other.logical_bytes();

    for (element, active) in masks.into_iter().enumerate() {
        if active {
            let range = element * width..(element + 1) * width;
            output_bytes[range.clone()].copy_from_slice(&current[range]);
        }
    }

    Ok(Some(Array::from_logical_bytes(output_type.clone(), &output_bytes)?))
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::programs::serialization::{MAXIMUM_SERIALIZED_RECORDS, SerializableOperation};
    use ryft_core::{
        ArrayReferenceTransformIndex, ArraySliceAxis, Dimension, DimensionBounds, Layout, LogicalMesh, Memory,
        MeshAxis, MeshAxisType, ReferenceError, Shape, Sharding, StridedLayout, UnreducedKind,
        check_operation_type_inference,
    };

    use crate::operations::KernelOperation;

    use super::*;

    #[test]
    fn test_kernel_memory_error_display() {
        assert_eq!(
            KernelMemoryError::UnmaskedWindowAccess { operation: MASKED_LOAD_OPERATION_NAME }.to_string(),
            format!(
                "kernel operation `{MASKED_LOAD_OPERATION_NAME}` accesses an invalid window element without a mask",
            ),
        );
        assert_eq!(
            KernelMemoryError::RequiresKernelInvocation { operation: SCRATCH_OPERATION_NAME }.to_string(),
            format!("kernel operation `{SCRATCH_OPERATION_NAME}` must run inside a kernel call"),
        );
        assert_eq!(
            KernelMemoryError::InvalidAlignment { alignment: 3 }.to_string(),
            format!("`{SCRATCH_OPERATION_NAME}` alignment `3` must be a positive power of two"),
        );
        assert_eq!(
            KernelMemoryError::Program(ProgramError::MalformedProgram("missing region".to_owned())).to_string(),
            "encountered malformed program: missing region",
        );
    }

    #[test]
    fn test_scratch_operation_new() {
        let referent = ArrayType::new_static(DataType::I32, vec![2, 3]);
        let operation = ScratchOperation::new(referent.clone(), 16).unwrap();
        assert_eq!(operation, ScratchOperation { referent: referent.clone(), alignment: 16 });
        assert_eq!(operation.referent(), &referent);
        assert_eq!(operation.alignment(), 16);
        assert_eq!(operation.name(), SCRATCH_OPERATION_NAME);

        let empty = ArrayType::new_static(DataType::I32, vec![0]);
        assert_eq!(ScratchOperation::new(empty.clone(), 1), Ok(ScratchOperation { referent: empty, alignment: 1 }));
    }

    #[test]
    fn test_scratch_operation_new_rejects_invalid_alignment() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        assert_eq!(
            ScratchOperation::new(referent.clone(), 0),
            Err(KernelMemoryError::InvalidAlignment { alignment: 0 }),
        );
        assert_eq!(ScratchOperation::new(referent, 3), Err(KernelMemoryError::InvalidAlignment { alignment: 3 }));
    }

    #[test]
    fn test_scratch_operation_new_rejects_non_physical_element_types() {
        for data_type in [DataType::Token, DataType::Zero] {
            assert_eq!(
                ScratchOperation::new(ArrayType::scalar(data_type), 1),
                Err(KernelMemoryError::Program(
                    TypeError::invalid(format!(
                        "`{SCRATCH_OPERATION_NAME}` referent element data type `{data_type}` must be physical",
                    ))
                    .into(),
                )),
            );
        }
    }

    #[test]
    fn test_scratch_operation_new_rejects_dynamic_storage() {
        let dimension = Dimension::Dynamic(DimensionVariable::new("size", DimensionBounds::unbounded()));
        let referent = ArrayType::new_static(DataType::I32, vec![2]).with_shape(Shape::new(vec![dimension]));
        assert_eq!(
            ScratchOperation::new(referent.clone(), 4),
            Err(KernelMemoryError::Program(
                TypeError::invalid(format!(
                    "cannot materialize a value of dynamically sized type `{referent}`; dynamically shaped values \
                     exist only in array programs over `ArrayIrOperation`",
                ))
                .into(),
            )),
        );
    }

    #[test]
    fn test_scratch_operation_encode() {
        let referent = ArrayType::new_static(DataType::F32, [2, 4]);
        let operation = ScratchOperation::new(referent.clone(), 16).unwrap();
        assert_eq!(
            operation.encode(&mut SerializationEncoder::new()),
            Ok(SerializedScratchOperation {
                referent: referent.encode(&mut SerializationEncoder::new()).unwrap(),
                alignment: 16,
            }),
        );
    }

    #[test]
    fn test_scratch_operation_decode() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::F32, [2, 4]), 16).unwrap();
        let wire = operation.encode(&mut SerializationEncoder::new()).unwrap();
        assert_eq!(ScratchOperation::decode(wire, &SerializationDecoder::new(Vec::new())), Ok(operation));

        // Decoding validates the wire representation through `ScratchOperation::new`.
        let wire = SerializedScratchOperation {
            referent: ArrayType::scalar(DataType::F32).encode(&mut SerializationEncoder::new()).unwrap(),
            alignment: 3,
        };

        assert_eq!(
            ScratchOperation::decode(wire, &SerializationDecoder::new(Vec::new())),
            Err(SerializationError::Program(ProgramError::custom(KernelMemoryError::InvalidAlignment {
                alignment: 3,
            }))),
        );
    }

    #[test]
    fn test_scratch_operation_type_inference() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);

        check_operation_type_inference!(
            operation = ScratchOperation::new(referent.clone(), 4).unwrap(),
            cases = [{
                input_types = [],
                output_types = [ArrayIrType::Reference(ReferenceType::new(referent.clone()))],
            }],
        );
    }

    #[test]
    fn test_scratch_operation_type_inference_rejects_non_zero_arity() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let operation = ScratchOperation::new(referent.clone(), 4).unwrap();

        check_operation_type_inference!(
            operation = operation.clone(),
            cases = [{ input_types = [ArrayIrType::Array(referent)], error = "expected 0 inputs but got 1" }],
        );

        assert_eq!(
            operation.infer_output_types(&[], &[RegionInterface::new(vec![], vec![], EffectClasses::NONE)]),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );
    }

    #[test]
    fn test_scratch_operation_effects() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap();
        assert_eq!(
            operation.effects().as_ref(),
            &Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap(),
        );
    }

    #[test]
    fn test_scratch_operation_rename_type_identities() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap();
        assert_eq!(operation.rename_type_identities(&TypeIdentityRenaming::new()), Ok(operation));
    }

    #[test]
    fn test_scratch_operation_render() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 16).unwrap();
        assert_eq!(operation.to_string(), "scratch [alignment=16]");
    }

    #[test]
    fn test_scratch_operation_base_input_count() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap();
        assert_eq!(operation.base_input_count(), 0);
    }

    #[test]
    fn test_scratch_operation_reference_access_descriptor() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap();
        assert!(operation.reference_access_descriptor(0).is_none());
    }

    #[test]
    fn test_scratch_operation_with_reference_access_transforms() {
        let operation = ScratchOperation::new(ArrayType::new_static(DataType::I32, vec![2]), 4).unwrap();
        assert_eq!(
            operation.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation {
                message: format!("`{SCRATCH_OPERATION_NAME}` cannot replace the reference transforms at input 0"),
            }),
        );
    }

    #[test]
    fn test_scratch_operation_interpretation_requires_kernel_invocation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        assert_eq!(
            context.bind(ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap(), vec![], &[]),
            Err(ProgramError::custom(KernelMemoryError::RequiresKernelInvocation {
                operation: SCRATCH_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_serialized_scratch_operation() {
        let wire = ScratchOperation::new(ArrayType::new_static(DataType::F32, [2, 4]), 16)
            .unwrap()
            .encode(&mut SerializationEncoder::new())
            .unwrap();
        let encoded = serde_json::to_string(&wire).unwrap();
        assert_eq!(serde_json::from_str::<SerializedScratchOperation>(&encoded).unwrap(), wire);

        let mut unexpected = serde_json::to_value(&wire).unwrap();
        unexpected["extra"] = serde_json::json!(true);
        assert!(serde_json::from_value::<SerializedScratchOperation>(unexpected).is_err());
    }

    #[test]
    fn test_masked_load_operation_new() {
        let operation = MaskedLoadOperation::new();
        assert_eq!(MaskedLoadOperation::default(), operation);
        assert_eq!(operation.name(), MASKED_LOAD_OPERATION_NAME);
        assert_eq!(operation.transforms(), &[]);
    }

    #[test]
    fn test_masked_load_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedLoadOperation::new().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);
    }

    #[test]
    fn test_masked_load_operation_type_inference() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let reference = ArrayIrType::Reference(ReferenceType::new(referent.clone()));
        let mask = ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, vec![2]));
        let other = ArrayIrType::Array(referent.clone());

        check_operation_type_inference!(
            operation = MaskedLoadOperation::new(),
            cases = [
                {
                    input_types = [reference.clone(), mask.clone(), other.clone()],
                    output_types = [other.clone()],
                },
                {
                    input_types = [reference.clone(), mask.clone()],
                    error = "expected 3 inputs but got 2",
                },
                {
                    input_types = [other.clone(), mask.clone(), other.clone()],
                    error = "expected reference type but got array type",
                },
                {
                    input_types = [reference.clone(), other.clone(), other.clone()],
                    error = "masked memory mask type `i32[2]` must be Boolean with referent shape `[2]`",
                },
                {
                    input_types = [
                        reference.clone(),
                        mask.clone(),
                        ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
                    ],
                    error = "masked memory input `2` type `i32[]` must exactly match referent type `i32[2]`",
                },
            ],
        );

        // The transforms select the referent view that the mask and the fill must match.
        let matrix = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![3, 2])));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));

        check_operation_type_inference!(
            operation = MaskedLoadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]),
            cases = [
                {
                    input_types = [matrix.clone(), mask.clone(), other.clone(), index],
                    output_types = [other.clone()],
                },
                {
                    input_types = [matrix, mask, other],
                    error = "expected 4 inputs but got 3",
                },
            ],
        );
    }

    #[test]
    fn test_masked_load_operation_effects() {
        assert_eq!(
            MaskedLoadOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_masked_load_operation_render() {
        assert_eq!(MaskedLoadOperation::new().to_string(), "masked_load");

        let operation = MaskedLoadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);
        assert_eq!(operation.to_string(), "masked_load [transforms=[index(axis=0, index=dynamic), slice(axes=[1:3])]]");
    }

    #[test]
    fn test_masked_load_operation_base_input_count() {
        // The inputs that bind dynamic transforms trail the base inputs and are not counted.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        assert_eq!(MaskedLoadOperation::new().with_transforms(transforms).base_input_count(), 3);
    }

    #[test]
    fn test_masked_load_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedLoadOperation::new().with_transforms(transforms);
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 3..4);
        assert!(operation.reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_masked_load_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedLoadOperation::new().with_transforms(transforms);
        assert_eq!(operation.with_reference_access_transforms(0, vec![]), Ok(MaskedLoadOperation::new()));
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{MASKED_LOAD_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_masked_load_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        let mask = ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap());
        let other = ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap());

        assert_eq!(
            context.bind(MaskedLoadOperation::new(), vec![], &[ArrayIrValue::Reference(reference), mask, other]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10i32, -2]).unwrap())]),
        );
    }

    #[test]
    fn test_masked_load_operation_interpretation_transforms() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let operation = MaskedLoadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);

        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(reference),
                    ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                    ArrayIrValue::Array(Array::scalar(-1i64).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![5i32, -2]).unwrap())]),
        );
    }

    #[test]
    fn test_masked_load_operation_interpretation_preserves_manual_variation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_vector = Sharding::replicated(manual_mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap();
        let varying_scalar = Sharding::replicated(manual_mesh, 0).with_varying_manual_axes(["m"]).unwrap();
        let reference = ArrayReference::new(Array::matrix(2, 2, vec![10i32, 20, 30, 40]).unwrap());
        let other_type = ArrayType::new_static(DataType::I32, vec![2]).with_sharding(varying_vector).unwrap();
        let other = Array::from_elements(other_type.clone(), &[-1i32, -2]).unwrap();
        let index_type = ArrayType::scalar(DataType::I64).with_sharding(varying_scalar).unwrap();
        let index = Array::from_elements(index_type, &[1i64]).unwrap();

        let operation = MaskedLoadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Dynamic,
        }]);

        for (mask_elements, expected_elements) in [([true, false], [30i32, -2]), ([false, false], [-1i32, -2])] {
            let outputs = context
                .bind(
                    operation.clone(),
                    vec![],
                    &[
                        ArrayIrValue::Reference(reference.clone()),
                        ArrayIrValue::Array(Array::vector(mask_elements.to_vec()).unwrap()),
                        ArrayIrValue::Array(other.clone()),
                        ArrayIrValue::Array(index.clone()),
                    ],
                )
                .unwrap();
            let ArrayIrValue::Array(output) = &outputs[0] else { unreachable!() };
            assert_eq!(output.r#type().as_ref(), &other_type);
            assert_eq!(output.elements::<i32>().unwrap(), expected_elements);
        }
    }

    #[test]
    fn test_masked_load_operation_interpretation_does_not_access_inactive_elements() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        reference.freeze().unwrap();
        let other = ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap());

        assert_eq!(
            context.bind(
                MaskedLoadOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::vector(vec![false, false]).unwrap()),
                    other.clone(),
                ],
            ),
            Ok(vec![other]),
        );
        assert_eq!(
            context.bind(
                MaskedLoadOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference),
                    ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                ],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
    }

    #[test]
    fn test_masked_store_operation_new() {
        let operation = MaskedStoreOperation::new();
        assert_eq!(MaskedStoreOperation::default(), operation);
        assert_eq!(operation.name(), MASKED_STORE_OPERATION_NAME);
        assert_eq!(operation.transforms(), &[]);
    }

    #[test]
    fn test_masked_store_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedStoreOperation::new().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);
    }

    #[test]
    fn test_masked_store_operation_type_inference() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let reference = ArrayIrType::Reference(ReferenceType::new(referent.clone()));
        let mask = ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, vec![2]));
        let value = ArrayIrType::Array(referent);

        check_operation_type_inference!(
            operation = MaskedStoreOperation::new(),
            cases = [
                {
                    input_types = [reference.clone(), value.clone(), mask.clone()],
                    output_types = [],
                },
                {
                    input_types = [reference.clone(), value.clone()],
                    error = "expected 3 inputs but got 2",
                },
                {
                    input_types = [reference.clone(), mask.clone(), mask.clone()],
                    error = "masked memory input `1` type `bool[2]` must exactly match referent type `i32[2]`",
                },
                {
                    input_types = [reference, value.clone(), ArrayIrType::Array(ArrayType::scalar(DataType::Boolean))],
                    error = "masked memory mask type `bool[]` must be Boolean with referent shape `[2]`",
                },
            ],
        );
    }

    #[test]
    fn test_masked_store_operation_effects() {
        assert_eq!(
            MaskedStoreOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_masked_store_operation_render() {
        assert_eq!(MaskedStoreOperation::new().to_string(), "masked_store");
        let operation = MaskedStoreOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 1,
            index: ArrayReferenceTransformIndex::Static(2),
        }]);
        assert_eq!(operation.to_string(), "masked_store [transforms=[index(axis=1, index=2)]]");
    }

    #[test]
    fn test_masked_store_operation_base_input_count() {
        // The inputs that bind dynamic transforms trail the base inputs and are not counted.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        assert_eq!(MaskedStoreOperation::new().with_transforms(transforms).base_input_count(), 3);
    }

    #[test]
    fn test_masked_store_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedStoreOperation::new().with_transforms(transforms);
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 3..4);
        assert!(operation.reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_masked_store_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedStoreOperation::new().with_transforms(transforms);
        assert_eq!(operation.with_reference_access_transforms(0, vec![]), Ok(MaskedStoreOperation::new()));
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{MASKED_STORE_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_masked_store_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let root = ArrayReference::new(Array::vector(vec![1i32, 2, 3]).unwrap());
        let operation = MaskedStoreOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }]);

        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(root.clone()),
                    ArrayIrValue::Array(Array::vector(vec![9i32, 8]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(root.read(), Ok(Array::vector(vec![1i32, 2, 8]).unwrap()));
    }

    #[test]
    fn test_masked_swap_operation_new() {
        let operation = MaskedSwapOperation::new();
        assert_eq!(MaskedSwapOperation::default(), operation);
        assert_eq!(operation.name(), MASKED_SWAP_OPERATION_NAME);
        assert_eq!(operation.transforms(), &[]);
    }

    #[test]
    fn test_masked_swap_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedSwapOperation::new().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);
    }

    #[test]
    fn test_masked_swap_operation_type_inference() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let reference = ArrayIrType::Reference(ReferenceType::new(referent.clone()));
        let mask = ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, vec![2]));
        let value = ArrayIrType::Array(referent);
        let wide = ArrayIrType::Array(ArrayType::new_static(DataType::I64, vec![2]));

        check_operation_type_inference!(
            operation = MaskedSwapOperation::new(),
            cases = [
                {
                    input_types = [reference.clone(), value.clone(), mask.clone(), value.clone()],
                    output_types = [value.clone()],
                },
                {
                    input_types = [reference.clone(), value.clone(), mask.clone()],
                    error = "expected 4 inputs but got 3",
                },
                {
                    input_types = [reference.clone(), wide.clone(), mask.clone(), value.clone()],
                    error = "masked memory input `1` type `i64[2]` must exactly match referent type `i32[2]`",
                },
                {
                    input_types = [reference.clone(), value.clone(), value.clone(), value.clone()],
                    error = "masked memory mask type `i32[2]` must be Boolean with referent shape `[2]`",
                },
                {
                    input_types = [reference, value.clone(), mask, wide],
                    error = "masked memory input `3` type `i64[2]` must exactly match referent type `i32[2]`",
                },
            ],
        );
    }

    #[test]
    fn test_masked_swap_operation_effects() {
        assert_eq!(
            MaskedSwapOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_masked_swap_operation_render() {
        assert_eq!(MaskedSwapOperation::new().to_string(), "masked_swap");
        let operation = MaskedSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Dynamic,
        }]);
        assert_eq!(operation.to_string(), "masked_swap [transforms=[index(axis=0, index=dynamic)]]");
    }

    #[test]
    fn test_masked_swap_operation_base_input_count() {
        // The inputs that bind dynamic transforms trail the base inputs and are not counted.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        assert_eq!(MaskedSwapOperation::new().with_transforms(transforms).base_input_count(), 4);
    }

    #[test]
    fn test_masked_swap_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedSwapOperation::new().with_transforms(transforms);
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 4..5);
        assert!(operation.reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_masked_swap_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedSwapOperation::new().with_transforms(transforms);
        assert_eq!(operation.with_reference_access_transforms(0, vec![]), Ok(MaskedSwapOperation::new()));
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{MASKED_SWAP_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_masked_swap_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::vector(vec![10i32, 20]).unwrap());
        assert_eq!(
            context.bind(
                MaskedSwapOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::vector(vec![3i32, 4]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10i32, -2]).unwrap())]),
        );
        assert_eq!(reference.read(), Ok(Array::vector(vec![3i32, 20]).unwrap()));
    }

    #[test]
    fn test_masked_swap_operation_interpretation_transforms() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap());
        let operation = MaskedSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Dynamic,
        }]);

        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::vector(vec![8i32, 9]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![-1i32, -2]).unwrap()),
                    ArrayIrValue::Array(Array::scalar(1i64).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![-1i32, 4]).unwrap())]),
        );
        assert_eq!(reference.read(), Ok(Array::matrix(2, 2, vec![1i32, 2, 3, 9]).unwrap()));
    }

    #[test]
    fn test_masked_swap_operation_interpretation_preserves_explicit_sharding() {
        // A masked access of a whole view preserves explicit dimension shardings without splitting individual elements.
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_sharding = Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded_type =
            ArrayType::new_static(DataType::I32, vec![4]).with_sharding(explicit_sharding.clone()).unwrap();
        let sharded_mask_type =
            ArrayType::new_static(DataType::Boolean, vec![4]).with_sharding(explicit_sharding).unwrap();
        let sharded_reference =
            ArrayReference::new(Array::from_elements(sharded_type.clone(), &[1i32, 2, 3, 4]).unwrap());
        let sharded_mask = Array::from_elements(sharded_mask_type, &[true, false, false, true]).unwrap();
        let replacement = Array::from_elements(sharded_type.clone(), &[10i32, 20, 30, 40]).unwrap();
        let fallback = Array::from_elements(sharded_type.clone(), &[-1i32, -2, -3, -4]).unwrap();

        assert_eq!(
            context.bind(
                MaskedSwapOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(sharded_reference.clone()),
                    ArrayIrValue::Array(replacement),
                    ArrayIrValue::Array(sharded_mask),
                    ArrayIrValue::Array(fallback),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::from_elements(sharded_type.clone(), &[1i32, -2, -3, 4]).unwrap())]),
        );
        assert_eq!(sharded_reference.read(), Ok(Array::from_elements(sharded_type, &[10i32, 2, 3, 40]).unwrap()));
    }

    #[test]
    fn test_masked_atomic_add_update_operation_new() {
        let operation = MaskedAtomicAddUpdateOperation::new();
        assert_eq!(MaskedAtomicAddUpdateOperation::default(), operation);
        assert_eq!(operation.name(), MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME);
        assert_eq!(operation.transforms(), &[]);
    }

    #[test]
    fn test_masked_atomic_add_update_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);
    }

    #[test]
    fn test_masked_atomic_add_update_operation_type_inference() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let reference = ArrayIrType::Reference(ReferenceType::new(referent.clone()));
        let mask_type = ArrayType::new_static(DataType::Boolean, vec![2]);
        let mask = ArrayIrType::Array(mask_type.clone());
        let value = ArrayIrType::Array(referent.clone());
        let boolean_reference = ArrayIrType::Reference(ReferenceType::new(mask_type.clone()));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("u", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sum_unreduced = referent
            .clone()
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["u"]).unwrap())
            .unwrap();
        let max_unreduced = referent
            .with_sharding(
                Sharding::replicated(mesh.clone(), 1)
                    .with_unreduced_axes(["u"])
                    .unwrap()
                    .with_unreduced_kind(UnreducedKind::Max)
                    .unwrap(),
            )
            .unwrap();

        let replicated_mask = ArrayIrType::Array(mask_type.with_sharding(Sharding::replicated(mesh, 1)).unwrap());

        check_operation_type_inference!(
            operation = MaskedAtomicAddUpdateOperation::new(),
            cases = [
                {
                    input_types = [reference.clone(), value.clone(), mask.clone()],
                    output_types = [],
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(sum_unreduced.clone())),
                        ArrayIrType::Array(sum_unreduced),
                        replicated_mask.clone(),
                    ],
                    output_types = [],
                },
                {
                    input_types = [reference.clone(), value.clone()],
                    error = "expected 3 inputs but got 2",
                },
                {
                    input_types = [reference.clone(), mask.clone(), mask.clone()],
                    error = "masked memory input `1` type `bool[2]` must exactly match referent type `i32[2]`",
                },
                {
                    input_types = [
                        reference,
                        value.clone(),
                        ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)),
                    ],
                    error = "masked memory mask type `bool[]` must be Boolean with referent shape `[2]`",
                },
                {
                    input_types = [boolean_reference, mask.clone(), mask.clone()],
                    error = format!(
                        "`{MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME}` does not support input data type `bool`",
                    ),
                },
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(max_unreduced.clone())),
                        ArrayIrType::Array(max_unreduced),
                        replicated_mask,
                    ],
                    error = format!(
                        "`{MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME}` supports only unreduced inputs of kind `sum` but \
                         got kind `max`",
                    ),
                },
            ],
        );

        // Transforms select the referent view that the update and mask must match.
        let matrix = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![3, 2])));
        let index = ArrayIrType::Array(ArrayType::scalar(DataType::I64));

        check_operation_type_inference!(
            operation = MaskedAtomicAddUpdateOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]),
            cases = [
                {
                    input_types = [matrix.clone(), value.clone(), mask.clone(), index],
                    output_types = [],
                },
                {
                    input_types = [matrix, value, mask],
                    error = "expected 4 inputs but got 3",
                },
            ],
        );
    }

    #[test]
    fn test_masked_atomic_add_update_operation_effects() {
        assert_eq!(
            MaskedAtomicAddUpdateOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::AtomicAccumulate }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_masked_atomic_add_update_operation_render() {
        assert_eq!(MaskedAtomicAddUpdateOperation::new().to_string(), "masked_atomic_add_update");

        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);
        assert_eq!(
            operation.to_string(),
            "masked_atomic_add_update [transforms=[index(axis=0, index=dynamic), slice(axes=[1:3])]]",
        );
    }

    #[test]
    fn test_masked_atomic_add_update_operation_base_input_count() {
        // The inputs that bind dynamic transforms trail the base inputs and are not counted.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        assert_eq!(MaskedAtomicAddUpdateOperation::new().with_transforms(transforms).base_input_count(), 3);
    }

    #[test]
    fn test_masked_atomic_add_update_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(transforms);
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 3..4);
        assert!(operation.reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_masked_atomic_add_update_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(transforms);
        assert_eq!(operation.with_reference_access_transforms(0, vec![]), Ok(MaskedAtomicAddUpdateOperation::new()));
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME}` has no reference access at input 1"),
            }),
        );
    }

    #[test]
    fn test_masked_atomic_add_update_operation_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let strided_type = ArrayType::new_static(DataType::I32, vec![2, 2])
            .with_layout(Layout::Strided(StridedLayout::new(vec![4, 8])));
        let reference = ArrayReference::new(Array::from_elements(strided_type.clone(), &[1i32, 2, 3, 4]).unwrap());
        let update = Array::from_elements(strided_type.clone(), &[10i32, 20, 30, 40]).unwrap();

        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(update.clone()),
                    ArrayIrValue::Array(Array::matrix(2, 2, vec![true, false, false, true]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(reference.read(), Ok(Array::from_elements(strided_type.clone(), &[11i32, 2, 3, 44]).unwrap()));

        // A fully active mask accumulates every element in place.
        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(update.clone()),
                    ArrayIrValue::Array(Array::matrix(2, 2, vec![true, true, true, true]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(reference.read(), Ok(Array::from_elements(strided_type, &[21i32, 22, 33, 84]).unwrap()));

        // A completely inactive mask never touches storage, even after the allocation is frozen.
        reference.freeze().unwrap();
        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(update.clone()),
                    ArrayIrValue::Array(Array::matrix(2, 2, vec![false, false, false, false]).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(
            context.bind(
                MaskedAtomicAddUpdateOperation::new(),
                vec![],
                &[
                    ArrayIrValue::Reference(reference),
                    ArrayIrValue::Array(update),
                    ArrayIrValue::Array(Array::matrix(2, 2, vec![true, false, false, false]).unwrap()),
                ],
            ),
            Err(ProgramError::custom(ReferenceError::Frozen)),
        );
    }

    #[test]
    fn test_masked_atomic_add_update_operation_interpretation_transforms() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayReference::new(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap());
        let operation = MaskedAtomicAddUpdateOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);

        assert_eq!(
            context.bind(
                operation,
                vec![],
                &[
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::vector(vec![10i32, 20]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()),
                    ArrayIrValue::Array(Array::scalar(-1i64).unwrap()),
                ],
            ),
            Ok(vec![]),
        );
        assert_eq!(reference.read(), Ok(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 26]).unwrap()));
    }

    #[test]
    fn test_masked_atomic_add_update_operation_interpretation_is_atomic() {
        // Partially masked atomic adds into the first element race with plain `add_update` calls into the second
        // element of the same storage. A partially masked add rewrites its whole view, so it must read and write in one
        // transaction of the allocation, or it would overwrite concurrent updates of its inactive elements.
        let reference = ArrayReference::new(Array::vector(vec![0i32, 0]).unwrap());
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
                    let inputs = [
                        ArrayIrValue::Reference(reference.clone()),
                        ArrayIrValue::Array(Array::vector(vec![1i32, 1]).unwrap()),
                        ArrayIrValue::Array(Array::vector(vec![true, false]).unwrap()),
                    ];
                    for _ in 0..1000 {
                        assert_eq!(context.bind(MaskedAtomicAddUpdateOperation::new(), vec![], &inputs), Ok(vec![]));
                    }
                });

                scope.spawn(|| {
                    let update = Array::vector(vec![0i32, 1]).unwrap();
                    for _ in 0..1000 {
                        assert_eq!(reference.add_update(&update), Ok(()));
                    }
                });
            }
        });

        assert_eq!(reference.read(), Ok(Array::vector(vec![2000i32, 2000]).unwrap()));
    }

    #[test]
    fn test_window_mask_operation_new() {
        let operation = WindowMaskOperation::new();
        assert_eq!(WindowMaskOperation::default(), operation);
        assert_eq!(operation.name(), WINDOW_MASK_OPERATION_NAME);
        assert_eq!(operation.transforms(), &[]);
        assert_eq!(operation.effects().as_ref(), Effects::empty());
    }

    #[test]
    fn test_window_mask_operation_with_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = WindowMaskOperation::new().with_transforms(transforms.clone());
        assert_eq!(operation.transforms(), transforms);
    }

    #[test]
    fn test_window_mask_operation_serialization() {
        // The transform list is always recorded, including when it is empty.
        let empty = WindowMaskOperation::new();
        assert_eq!(serde_json::to_string(&empty).unwrap(), r#"{"transforms":[]}"#);
        assert_eq!(serde_json::from_str::<WindowMaskOperation>(r#"{"transforms":[]}"#).unwrap(), empty);
        assert!(serde_json::from_str::<WindowMaskOperation>("{}").is_err());

        let viewed = WindowMaskOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);
        let json = serde_json::to_string(&viewed).unwrap();
        assert_eq!(serde_json::from_str::<WindowMaskOperation>(&json).unwrap(), viewed);

        // The containing family charges the two transforms and the one slice axis to the record budget, which they
        // bring exactly to its limit here.
        let mut encoder = SerializationEncoder::new();
        encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 3).unwrap();
        let wire = <KernelOperation>::WindowMask(viewed.clone()).encode(&[], &mut encoder).unwrap();

        assert_eq!(
            encoder.reserve_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        let decoder = SerializationDecoder::new(Vec::new());
        decoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 3).unwrap();
        assert_eq!(<KernelOperation>::decode(wire, &[], &decoder), Ok(<KernelOperation>::WindowMask(viewed)));
        assert_eq!(
            decoder.reserve_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_window_mask_operation_type_inference() {
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![2, 3])));
        let dimension =
            Dimension::Dynamic(DimensionVariable::new("size", DimensionBounds::non_negative(Some(4)).unwrap()));
        let dynamic = ArrayType::new(DataType::I32, Shape::new(vec![dimension]));

        check_operation_type_inference!(
            operation = WindowMaskOperation::new(),
            cases = [
                {
                    input_types = [reference.clone()],
                    output_types = [ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, vec![2, 3]))],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayIrType::Array(ArrayType::new_static(DataType::I32, vec![2]))],
                    error = format!("`{WINDOW_MASK_OPERATION_NAME}` input type `i32[2]` must be an array reference"),
                },
                {
                    input_types = [ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))],
                    error = format!(
                        "`{WINDOW_MASK_OPERATION_NAME}` referent element data type `token` must be physical",
                    ),
                },
                {
                    input_types = [ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Zero)))],
                    error = format!(
                        "`{WINDOW_MASK_OPERATION_NAME}` referent element data type `zero` must be physical",
                    ),
                },
                {
                    input_types = [ArrayIrType::Reference(ReferenceType::new(dynamic.clone()))],
                    error = format!(
                        "`{WINDOW_MASK_OPERATION_NAME}` referent type `{dynamic}` must have a static shape",
                    ),
                },
            ],
        );

        assert_eq!(
            WindowMaskOperation::new().infer_output_types(
                std::slice::from_ref(&reference),
                &[RegionInterface::new(vec![], vec![], EffectClasses::NONE)],
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );

        // Transforms, memory placement, dimension sharding, reduced axes, and manual variation propagate to the Boolean
        // output while explicit layouts and pending reduction state are cleared.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("u", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();

        let referent_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])])
                .unwrap()
                .with_reduced_axes(["r"])
                .unwrap()
                .with_unreduced_axes(["u"])
                .unwrap();
        let referent = ArrayType::new_static(DataType::I32, vec![3, 2])
            .with_layout(Layout::Strided(StridedLayout::new(vec![8, 4])))
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(referent_sharding)
            .unwrap();
        let index_sharding = Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["m"]).unwrap();
        let index = ArrayType::scalar(DataType::I64)
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(index_sharding)
            .unwrap();

        let expected_sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])
            .unwrap()
            .with_reduced_axes(["r"])
            .unwrap()
            .with_varying_manual_axes(["m"])
            .unwrap();
        let expected = ArrayType::new_static(DataType::Boolean, vec![2])
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(expected_sharding)
            .unwrap();

        check_operation_type_inference!(
            operation = WindowMaskOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Dynamic,
            }]),
            cases = [
                {
                    input_types = [
                        ArrayIrType::Reference(ReferenceType::new(referent.clone())),
                        ArrayIrType::Array(index),
                    ],
                    output_types = [ArrayIrType::Array(expected)],
                },
                {
                    input_types = [ArrayIrType::Reference(ReferenceType::new(referent))],
                    error = "expected 2 inputs but got 1",
                },
            ],
        );
    }

    #[test]
    fn test_window_mask_operation_render() {
        assert_eq!(WindowMaskOperation::new().to_string(), "window_mask");

        let operation = WindowMaskOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
        ]);
        assert_eq!(operation.to_string(), "window_mask [transforms=[index(axis=0, index=dynamic), slice(axes=[1:3])]]");
    }

    #[test]
    fn test_window_mask_operation_base_input_count() {
        assert_eq!(WindowMaskOperation::new().base_input_count(), 1);
    }

    #[test]
    fn test_window_mask_operation_reference_access_descriptor() {
        assert!(WindowMaskOperation::new().reference_access_descriptor(0).is_none());
    }

    #[test]
    fn test_window_mask_operation_with_reference_access_transforms() {
        assert_eq!(
            WindowMaskOperation::new().with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation {
                message: format!("`{WINDOW_MASK_OPERATION_NAME}` cannot replace the reference transforms at input 0"),
            }),
        );
    }

    #[test]
    fn test_window_mask_operation_interpretation_requires_kernel_invocation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = ArrayIrValue::Reference(ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap()));
        assert_eq!(
            context.bind(WindowMaskOperation::new(), vec![], &[reference]),
            Err(ProgramError::custom(KernelMemoryError::RequiresKernelInvocation {
                operation: WINDOW_MASK_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_async_copy_operation_new() {
        let operation = AsyncCopyOperation::new();
        assert_eq!(AsyncCopyOperation::default(), operation);
        assert_eq!(operation.name(), ASYNC_COPY_OPERATION_NAME);
        assert_eq!(operation.source_transforms(), &[]);
        assert_eq!(operation.destination_transforms(), &[]);
    }

    #[test]
    fn test_async_copy_operation_with_source_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = AsyncCopyOperation::new().with_source_transforms(transforms.clone());
        assert_eq!(operation.source_transforms(), transforms);
    }

    #[test]
    fn test_async_copy_operation_with_destination_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = AsyncCopyOperation::new().with_destination_transforms(transforms.clone());
        assert_eq!(operation.destination_transforms(), transforms);
    }

    #[test]
    fn test_async_copy_operation_type_inference() {
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![2])));
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let zero = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Zero)));
        let different = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, vec![3])));

        check_operation_type_inference!(
            operation = AsyncCopyOperation::new(),
            cases = [
                {
                    input_types = [reference.clone(), reference.clone()],
                    output_types = [token.clone()],
                },
                {
                    input_types = [reference.clone()],
                    error = "expected 2 inputs but got 1",
                },
                {
                    input_types = [token.clone(), token],
                    error = format!("`{ASYNC_COPY_OPERATION_NAME}` cannot copy effect tokens"),
                },
                {
                    input_types = [zero.clone(), zero],
                    error = format!("`{ASYNC_COPY_OPERATION_NAME}` cannot copy structural zeros"),
                },
                {
                    input_types = [reference, different],
                    error = format!(
                        "`{ASYNC_COPY_OPERATION_NAME}` source type `i32[2]` and destination type `i32[3]` must have \
                         identical shapes, element types, and sharding",
                    ),
                },
            ],
        );
    }

    #[test]
    fn test_async_copy_operation_type_inference_transforms() {
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [2, 3])));
        let destination = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::I32, [5])));

        check_operation_type_inference!(
            operation = AsyncCopyOperation::new()
                .with_source_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }])
                .with_destination_transforms(vec![ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(1, 3, 1)],
                }]),
            cases = [
                {
                    input_types = [
                        source.clone(),
                        destination.clone(),
                        ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
                    ],
                    output_types = [ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))],
                },
                {
                    input_types = [source, destination],
                    error = "expected 3 inputs but got 2",
                },
            ],
        );
    }

    #[test]
    fn test_async_copy_operation_effects() {
        assert_eq!(
            AsyncCopyOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Write },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_async_copy_operation_render() {
        assert_eq!(AsyncCopyOperation::new().to_string(), "async_copy");

        // Empty paths are omitted, so a copy with only one viewed input renders only that input's path.
        let source = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let destination = vec![
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] },
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(2) },
        ];

        assert_eq!(
            AsyncCopyOperation::new().with_source_transforms(source.clone()).to_string(),
            "async_copy [source_transforms=[index(axis=0, index=dynamic)]]",
        );
        assert_eq!(
            AsyncCopyOperation::new().with_destination_transforms(destination.clone()).to_string(),
            "async_copy [destination_transforms=[slice(axes=[1:4]), index(axis=0, index=2)]]",
        );

        // Long metadata wraps one field per line, indented relative to the owning instruction.
        assert_eq!(
            AsyncCopyOperation::new()
                .with_source_transforms(source)
                .with_destination_transforms(destination)
                .to_string(),
            indoc! {"
                async_copy [
                    source_transforms=[index(axis=0, index=dynamic)],
                    destination_transforms=[slice(axes=[1:4]), index(axis=0, index=2)],
                ]"},
        );
    }

    #[test]
    fn test_async_copy_operation_base_input_count() {
        // The inputs that bind dynamic transforms trail the base inputs and are not counted.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = AsyncCopyOperation::new()
            .with_source_transforms(transforms.clone())
            .with_destination_transforms(transforms);
        assert_eq!(operation.base_input_count(), 2);
    }

    #[test]
    fn test_async_copy_operation_reference_access_descriptor() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = AsyncCopyOperation::new().with_source_transforms(transforms.clone());
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 2..3);
        assert_eq!(operation.reference_access_descriptor(1).unwrap().bindings(), 3..3);

        // Destination transform bindings follow the source transform bindings.
        let operation = operation.with_destination_transforms(transforms);
        assert_eq!(operation.reference_access_descriptor(1).unwrap().bindings(), 3..4);
        assert!(operation.reference_access_descriptor(2).is_none());
    }

    #[test]
    fn test_async_copy_operation_with_reference_access_transforms() {
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let operation = AsyncCopyOperation::new()
            .with_source_transforms(transforms.clone())
            .with_destination_transforms(transforms.clone());
        let replaced = operation.with_reference_access_transforms(0, vec![]).unwrap();

        assert_eq!(replaced, AsyncCopyOperation::new().with_destination_transforms(transforms.clone()));
        assert_eq!(replaced.reference_access_descriptor(1).unwrap().bindings(), 2..3);
        assert_eq!(
            operation.with_reference_access_transforms(1, vec![]),
            Ok(AsyncCopyOperation::new().with_source_transforms(transforms)),
        );
        assert_eq!(
            operation.with_reference_access_transforms(2, vec![]),
            Err(ProgramError::InvalidArgument {
                message: format!("`{ASYNC_COPY_OPERATION_NAME}` has no reference access at input 2"),
            }),
        );
    }

    #[test]
    fn test_async_copy_operation_interpretation_requires_kernel_invocation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let source = ArrayIrValue::Reference(ArrayReference::new(Array::scalar(1i32).unwrap()));
        let destination = ArrayIrValue::Reference(ArrayReference::new(Array::scalar(0i32).unwrap()));
        assert_eq!(
            context.bind(AsyncCopyOperation::new(), vec![], &[source, destination]),
            Err(ProgramError::custom(KernelMemoryError::RequiresKernelInvocation {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_wait_operation_new() {
        let operation = WaitOperation::new();
        assert_eq!(<WaitOperation as Default>::default(), operation);
        assert_eq!(operation.name(), WAIT_OPERATION_NAME);
        assert_eq!(operation.to_string(), WAIT_OPERATION_NAME);
    }

    #[test]
    fn test_wait_operation_type_inference() {
        let token = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)));
        let invalid = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));

        check_operation_type_inference!(
            operation = WaitOperation::new(),
            cases = [
                {
                    input_types = [token.clone()],
                    output_types = [],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [invalid.clone()],
                    error = format!("`{WAIT_OPERATION_NAME}` input type `{invalid}` must be `{token}`"),
                },
            ],
        );

        assert_eq!(
            WaitOperation::new().infer_output_types(
                std::slice::from_ref(&token),
                &[RegionInterface::new(vec![], vec![], EffectClasses::NONE)],
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );
    }

    #[test]
    fn test_wait_operation_effects() {
        assert_eq!(
            WaitOperation::new().effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_wait_operation_base_input_count() {
        assert_eq!(WaitOperation::new().base_input_count(), 1);
    }

    #[test]
    fn test_wait_operation_reference_access_descriptor() {
        let wait = WaitOperation::new();
        let descriptor = wait.reference_access_descriptor(0).unwrap();
        assert_eq!(descriptor.transforms(), &[]);
        assert_eq!(descriptor.bindings(), 1..1);
        assert!(WaitOperation::new().reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_wait_operation_with_reference_access_transforms() {
        assert_eq!(WaitOperation::new().with_reference_access_transforms(0, vec![]), Ok(WaitOperation::new()));

        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        assert_eq!(
            WaitOperation::new().with_reference_access_transforms(0, vec![transform]),
            Err(ProgramError::UnsupportedOperation {
                message: format!("`{WAIT_OPERATION_NAME}` cannot replace the reference transforms at input 0"),
            }),
        );
        assert_eq!(
            WaitOperation::new().with_reference_access_transforms(1, vec![]),
            Err(ProgramError::UnsupportedOperation {
                message: format!("`{WAIT_OPERATION_NAME}` cannot replace the reference transforms at input 1"),
            }),
        );
    }

    #[test]
    fn test_wait_operation_interpretation_requires_kernel_invocation() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let token = ArrayIrValue::Reference(ArrayReference::new(
            Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap(),
        ));

        assert_eq!(
            context.bind(WaitOperation::new(), vec![], &[token]),
            Err(ProgramError::custom(KernelMemoryError::RequiresKernelInvocation { operation: WAIT_OPERATION_NAME })),
        );
    }

    #[test]
    fn test_validate_masked_types() {
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let mask = ArrayType::new_static(DataType::Boolean, vec![2]);
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Ok(referent.clone()),
        );

        // Both a matching varying mask and an unsharded invariant mask are accepted on a varying referent.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh, 1).with_varying_manual_axes(["m"]).unwrap();
        let varying_referent = referent.with_sharding(varying.clone()).unwrap();

        for mask in [mask.clone().with_sharding(varying).unwrap(), mask] {
            assert_eq!(
                validate_masked_types(
                    &[
                        ReferenceType::new(varying_referent.clone()).into(),
                        mask.into(),
                        varying_referent.clone().into(),
                    ],
                    &[],
                    3,
                    1,
                    &[],
                    ReferenceAccessMode::ReadWrite,
                ),
                Ok(varying_referent.clone()),
            );
        }
    }

    #[test]
    fn test_validate_masked_types_rejects_arity_shape_and_value_types() {
        // The input count includes the base inputs, and no regions are accepted.
        assert_eq!(
            validate_masked_types(&[], &[], 3, 1, &[], ReferenceAccessMode::Read),
            Err(TypeError::invalid("expected 3 inputs but got 0")),
        );

        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let mask = ArrayType::new_static(DataType::Boolean, vec![2]);
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), mask.into(), referent.clone().into()],
                &[RegionInterface::new(vec![], vec![], EffectClasses::NONE)],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );

        // The mask must have the shape of the referent.
        let mask = ArrayType::new_static(DataType::Boolean, vec![1]);
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{mask}` must be Boolean with referent shape `{}`",
                referent.shape(),
            ))),
        );

        // Every value input must have exactly the referent type.
        let value = ArrayType::new_static(DataType::F32, vec![2]);
        let mask = ArrayType::new_static(DataType::Boolean, vec![2]);
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), value.clone().into(), mask.into()],
                &[],
                3,
                2,
                &[],
                ReferenceAccessMode::Write,
            ),
            Err(TypeError::invalid(format!(
                "masked memory input `1` type `{value}` must exactly match referent type `{referent}`",
            ))),
        );
    }

    #[test]
    fn test_validate_masked_types_rejects_non_physical_memory_and_sharding_mismatches() {
        // Non-physical referent element data types are rejected.
        for data_type in [DataType::Token, DataType::Zero] {
            let referent = ArrayType::scalar(data_type);
            let mask = ArrayType::scalar(DataType::Boolean);
            assert_eq!(
                validate_masked_types(
                    &[ReferenceType::new(referent.clone()).into(), mask.into(), referent.into()],
                    &[],
                    3,
                    1,
                    &[],
                    ReferenceAccessMode::Read,
                ),
                Err(TypeError::invalid(format!(
                    "masked memory referent element data type `{data_type}` must be physical",
                ))),
            );
        }

        // Masks in a different memory space are rejected.
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let host_mask = ArrayType::new_static(DataType::Boolean, vec![2]).with_memory(Memory::Host { pinned: false });
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), host_mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{host_mask}` and referent type `{referent}` must share one memory space",
            ))),
        );

        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mask_base = ArrayType::new_static(DataType::Boolean, vec![2]);

        // Unreduced masks are rejected.
        let unreduced_mask = mask_base
            .clone()
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();

        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), unreduced_mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{unreduced_mask}` must not carry unreduced state",
            ))),
        );

        // Masks on a different mesh are rejected.
        let sharded_referent = referent.clone().with_sharding(Sharding::replicated(mesh.clone(), 1)).unwrap();
        let wrong_mesh_mask = mask_base.clone().with_sharding(Sharding::replicated(other_mesh, 1)).unwrap();
        assert_eq!(
            validate_masked_types(
                &[
                    ReferenceType::new(sharded_referent.clone()).into(),
                    wrong_mesh_mask.clone().into(),
                    sharded_referent.clone().into(),
                ],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{wrong_mesh_mask}` and referent type `{sharded_referent}` must use the same \
                 mesh",
            ))),
        );

        // Masks varying over a manual axis in the referent's reduction state or absent from the referent's variation
        // are rejected.
        let varying_mask = mask_base
            .clone()
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["m"]).unwrap())
            .unwrap();
        let reduced_referent = referent
            .clone()
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["m"]).unwrap())
            .unwrap();

        assert_eq!(
            validate_masked_types(
                &[
                    ReferenceType::new(reduced_referent.clone()).into(),
                    varying_mask.clone().into(),
                    reduced_referent.into(),
                ],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{varying_mask}` must be invariant over referent reduction axis `m`",
            ))),
        );
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), varying_mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Write,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{varying_mask}` varies over manual axis `m` that referent type `{referent}` \
                 does not vary over",
            ))),
        );

        // Mismatched dimension shardings and sharded masks on unsharded referents are rejected.
        let split_mask = mask_base
            .clone()
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();

        assert_eq!(
            validate_masked_types(
                &[
                    ReferenceType::new(sharded_referent.clone()).into(),
                    split_mask.clone().into(),
                    sharded_referent.into(),
                ],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{split_mask}` and referent type `{}` must have matching dimension shardings",
                referent.clone().with_sharding(Sharding::replicated(mesh.clone(), 1)).unwrap(),
            ))),
        );

        let replicated_mask = mask_base.with_sharding(Sharding::replicated(mesh, 1)).unwrap();
        assert_eq!(
            validate_masked_types(
                &[ReferenceType::new(referent.clone()).into(), replicated_mask.clone().into(), referent.clone().into()],
                &[],
                3,
                1,
                &[],
                ReferenceAccessMode::Read,
            ),
            Err(TypeError::invalid(format!(
                "masked memory mask type `{replicated_mask}` cannot be sharded when referent type `{referent}` is \
                 unsharded",
            ))),
        );
    }

    #[test]
    fn test_interpret_masked_memory() {
        // A load returns the active elements of the view.
        let reference = ArrayReference::new(Array::scalar(9i32).unwrap());
        let other = Array::scalar(-1i32).unwrap();
        assert_eq!(
            interpret_masked_memory(
                &reference,
                &Array::scalar(true).unwrap(),
                None,
                Some(&other),
                reference.r#type().referent(),
            ),
            Ok(Some(Array::scalar(9i32).unwrap())),
        );

        // An empty view has no active elements, so its load returns the fallback.
        let empty = ArrayReference::new(Array::vector(Vec::<i32>::new()).unwrap());
        let other = Array::vector(Vec::<i32>::new()).unwrap();
        assert_eq!(
            interpret_masked_memory(
                &empty,
                &Array::vector(Vec::<bool>::new()).unwrap(),
                None,
                Some(&other),
                empty.r#type().referent(),
            ),
            Ok(Some(other)),
        );

        // A store returns nothing. It blends a partially active view and writes a fully active one as a whole.
        let reference = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let referent = ArrayType::new_static(DataType::I32, vec![2]);
        let replacement = Array::vector(vec![10i32, 20]).unwrap();
        let partial = Array::vector(vec![false, true]).unwrap();
        let full = Array::vector(vec![true, true]).unwrap();

        assert_eq!(interpret_masked_memory(&reference, &partial, Some(&replacement), None, &referent), Ok(None));
        assert_eq!(reference.read(), Ok(Array::vector(vec![1i32, 20]).unwrap()));
        assert_eq!(interpret_masked_memory(&reference, &full, Some(&replacement), None, &referent), Ok(None));
        assert_eq!(reference.read(), Ok(replacement.clone()));

        // A fully active swap exchanges the whole view and takes nothing from the fallback.
        let next = Array::vector(vec![3i32, 4]).unwrap();
        let fallback = Array::vector(vec![-1i32, -2]).unwrap();
        assert_eq!(
            interpret_masked_memory(&reference, &full, Some(&next), Some(&fallback), &referent),
            Ok(Some(replacement)),
        );
        assert_eq!(reference.read(), Ok(next));

        // Strided layouts are preserved across masked updates and loads of a whole view.
        let strided_type = ArrayType::new_static(DataType::I32, vec![2, 2])
            .with_layout(Layout::Strided(StridedLayout::new(vec![4, 8])));
        let strided_reference =
            ArrayReference::new(Array::from_elements(strided_type.clone(), &[1i32, 2, 3, 4]).unwrap());
        let replacement = Array::from_elements(strided_type.clone(), &[10i32, 20, 30, 40]).unwrap();
        let fallback = Array::from_elements(strided_type.clone(), &[-1i32, -2, -3, -4]).unwrap();
        let mask = Array::matrix(2, 2, vec![true, false, false, true]).unwrap();

        assert_eq!(
            interpret_masked_memory(&strided_reference, &mask, Some(&replacement), Some(&fallback), &strided_type),
            Ok(Some(Array::from_elements(strided_type.clone(), &[1i32, -2, -3, 4]).unwrap())),
        );
        assert_eq!(strided_reference.read(), Ok(Array::from_elements(strided_type, &[10i32, 2, 3, 40]).unwrap()));
    }
}
