//! Reference access from Rust functions called by a [`kernel`](ryft_macros::kernel) body.
//!
//! A caller passes `&source` for shared access and `&mut destination` for exclusive access. The function borrows
//! handles that preserve the selected reference views, window policies, and tile metadata. Its array values use the
//! same projected type `V` as ordinary kernel helper arguments and results.
//!
//! ```rust
//! # use ryft_core::ProgramError;
//! # use ryft_kernels::{KernelRead, KernelWrite};
//! fn copy<V>(source: &impl KernelRead<V>, destination: &mut impl KernelWrite<V>) -> Result<(), ProgramError> {
//!     let value = source.load_or(0i32)?;
//!     destination.store(&value)
//! }
//! ```
//!
//! Shared reads can overlap. Two handles to the same root, at least one of them mutable, must select provably disjoint
//! static views. The permission applies to the whole view even if the function only loads or stores one tile.
//! [`KernelDefinition::verify`](crate::KernelDefinition::verify) still checks initialization, outstanding copies, and
//! conflicting writes in the staged program.

use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArrayReferenceTransformPath, ArraySliceAxis, ArrayType,
    DataType, ProgramError, ProjectedValue, ReferenceAccessMode, ReferenceAtomicAddUpdate, ReferenceMemberType,
    ReferenceRead, ReferenceSwap, ReferenceView, ReferenceWrite, StagingContext, Tracer, Type, TypeError, Typed,
    ValueProjection,
};

use crate::initialization::slice_axes_overlap;
use crate::mappings::BoundaryPolicy;
use crate::operations::{KernelExtension, KernelOperation};

use super::{
    KernelContextExtension, KernelFill, KernelReferenceTarget, KernelStatementResult, StaticReference, kernel_input,
    kernel_output, validate_kernel_tracer,
};

/// Read access to an array reference or view in a kernel helper. A load returns an immutable snapshot at the
/// point of the access. Reads from scratch and output windows require prior initialization. All functions propagate
/// [`ProgramError`]s from checking the selection and staging the access. `V` is the array type of the helper. Use these
/// functions for whole references and their indexed or sliced views and [`TileRead`] for tile views.
pub trait KernelRead<V> {
    /// Loads the selected array. A masked window requires [`Self::load_or`] or [`Self::load_where`] instead.
    fn load(&self) -> Result<V, ProgramError>;

    /// Loads the selected array with padding elements filled by `other` converted to the referent element type.
    fn load_or(&self, other: impl KernelFill) -> Result<V, ProgramError>;

    /// Loads valid elements selected by the Boolean `mask`, filling the remaining elements with `other`.
    fn load_where(&self, mask: &V, other: impl KernelFill) -> Result<V, ProgramError>;

    /// Returns the Boolean mask of valid elements in this view of the current window.
    fn window_mask(&self) -> Result<V, ProgramError>;
}

/// Read access to a tile view in a kernel helper. As with [`KernelRead`], a load returns an immutable snapshot and
/// requires prior initialization of scratch and output windows.
///
/// `V` is the array type of the helper. The tile index type `I` defaults to `V`. Use `TileRead<V, I>` in a helper
/// generic over both types to accept dimensions as well, preserving their bounds when selecting a tile.
pub trait TileRead<V, I = V> {
    /// Loads a tile with the shape and optional padding declared by the caller. Each index is a dimension or a
    /// non-negative rank-0 integer array counting tiles along one axis. Without padding, every index must select a
    /// complete tile. With or without padding, verification rejects a source view that includes padding from a masked
    /// parameter window.
    fn tile_load(&self, indices: &[I]) -> Result<V, ProgramError>;
}

/// Exclusive access to a reference or view in a kernel helper. A function receives this handle by mutable
/// borrow. Writes become visible to subsequent reads through the handle in program order. All functions propagate
/// [`ProgramError`]s from checking the selection and staging the access. Use these functions for whole references and
/// their indexed or sliced views and [`TileWrite`] for tile views.
pub trait KernelWrite<V>: KernelRead<V> {
    /// Replaces the selected array with `value`. Only elements in the full array are published.
    fn store(&mut self, value: &V) -> Result<(), ProgramError>;

    /// Replaces valid elements selected by the Boolean `mask` with the corresponding elements of `value`.
    fn store_where(&mut self, value: &V, mask: &V) -> Result<(), ProgramError>;

    /// Replaces the selected array and returns its previous value. An unused result permits lowering the swap to a
    /// [store](crate::KernelSwapLowering::Store). Use [`Self::swap_where`] if the result could expose padding.
    fn swap(&mut self, value: &V) -> Result<V, ProgramError>;

    /// Replaces valid elements selected by `mask` and returns their previous values, filling the rest with `other`.
    fn swap_where(&mut self, value: &V, mask: &V, other: impl KernelFill) -> Result<V, ProgramError>;

    /// Adds `value` into the valid elements of the view in program order.
    fn accumulate(&mut self, value: &V) -> Result<(), ProgramError>;

    /// Atomically adds `value` to the selected array.
    fn atomic_accumulate(&mut self, value: &V) -> Result<(), ProgramError>;

    /// Atomically adds `value` to the valid elements selected by the Boolean `mask`.
    fn atomic_accumulate_where(&mut self, value: &V, mask: &V) -> Result<(), ProgramError>;
}

/// Exclusive access to a tile view in a kernel helper. A function receives this handle by mutable borrow. As with
/// [`KernelWrite`], writes become visible to subsequent reads through the handle in program order. The tile index
/// type `I` has the same role as in [`TileRead`].
pub trait TileWrite<V, I = V>: TileRead<V, I> {
    /// Writes a tile of the shape declared by the caller. Each index is a dimension or a non-negative rank-0 integer
    /// array counting tiles along one axis. A store always clips at the edges of the view and its valid window, even
    /// when the caller declared no padding. A tile beyond the last element writes nothing.
    fn tile_store(&mut self, indices: &[I], value: &V) -> Result<(), ProgramError>;

    /// Atomically adds each valid element of `value` to an initialized tile selected as in [`Self::tile_store`].
    fn tile_atomic_accumulate(&mut self, indices: &[I], value: &V) -> Result<(), ProgramError>;

    /// Adds into an initialized `F32` parameter under the [tile reduction contract](crate::TileStoreOperation).
    fn tile_reduce_sum(&mut self, indices: &[I], value: &V) -> Result<(), ProgramError>;
}

/// Handle borrowed by the generated Rust call. Keep the root private so a function cannot drop its view or access
/// policy by using the handle as a [`KernelReferenceTarget`].
#[doc(hidden)]
pub struct KernelReference<'o, C: StagingContext<Type = ArrayIrType>> {
    /// Trace in which the handle and its array arguments must be live.
    context: &'o C,

    /// Root and captured selections, including all dynamic indices in order.
    view: ReferenceView<Tracer<C>, ArrayReferenceTransform, Tracer<C>>,

    /// Window policy inherited from the original parameter.
    boundary: BoundaryPolicy,

    /// Whether the call explicitly requested a mutable borrow.
    writable: bool,

    /// Identity of a root carried into a nested region under multiple local names.
    identity: Option<usize>,

    /// Shape and optional padding captured when the caller declared the tile view.
    tile: Option<(Vec<usize>, Option<Array>)>,
}

impl<'o, C: StagingContext<Type = ArrayIrType>> KernelReference<'o, C> {
    /// Resolves the target without staging a memory access. Validate every binding even if the function ignores it.
    pub fn new(
        context: &'o C,
        target: &impl KernelReferenceTarget<Tracer<C>>,
        boundary: BoundaryPolicy,
        writable: bool,
    ) -> Result<Self, ProgramError> {
        let mode = if writable { ReferenceAccessMode::Write } else { ReferenceAccessMode::Read };
        let reference = StaticReference::new(target, mode)?;

        validate_kernel_tracer(context, reference.root)?;

        for binding in &reference.bindings {
            validate_kernel_tracer(context, binding)?;
        }

        if matches!(reference.referent.data_type(), DataType::Token | DataType::Zero) {
            return Err(TypeError::invalid("kernel helper references require a physical element type").into());
        }

        Ok(Self { context, view: reference.into_view()?, boundary, writable, identity: None, tile: None })
    }

    /// Carries the caller's root identity through nested regions whose distinct input atoms can alias one root.
    #[inline]
    pub fn with_identity(mut self, index: usize) -> Self {
        self.identity = Some(index);
        self
    }

    /// Restricts the handle to tiles of the declared shape, retaining the optional load padding.
    pub fn tiles(
        mut self,
        shape: impl Into<Vec<usize>>,
        padding: Option<impl KernelFill>,
    ) -> Result<Self, ProgramError> {
        let shape = shape.into();
        let view_type = self.view.r#type();
        let referent = view_type.referent();
        if shape.len() != referent.rank() {
            return Err(TypeError::invalid("kernel helper tile shape must match the reference rank").into());
        }

        let padding = padding.map(|fill| fill.into_scalar(referent.data_type())).transpose()?;
        self.tile = Some((shape, padding));
        Ok(self)
    }

    /// Rejects aliases that could conflict before the function stages any operations through its handles.
    pub fn validate_aliases(references: &[&Self]) -> Result<(), ProgramError> {
        for (index, first) in references.iter().enumerate() {
            for second in &references[..index] {
                if !first.writable && !second.writable {
                    continue;
                }
                if first.view.root() != second.view.root()
                    && (first.identity.is_none() || first.identity != second.identity)
                {
                    continue;
                }

                if let (Some(left), Some(right)) = (first.slice_axes(), second.slice_axes())
                    && !slice_axes_overlap(&left, &right)
                {
                    continue;
                }
                return Err(TypeError::invalid(
                    "kernel helper references must be statically disjoint when either is mutable",
                )
                .into());
            }
        }
        Ok(())
    }

    /// Composes static slices and indices into the root coordinates used by initialization analysis.
    fn slice_axes(&self) -> Option<Vec<ArraySliceAxis>> {
        let mut path = ArrayReferenceTransformPath::root();

        for bound in self.view.path().bound_transforms() {
            if !bound.bindings().is_empty() {
                return None;
            }

            path.push_transform(bound.transform().clone());
        }
        path.root_slice_axes(self.view.root().r#type().referent()?)
    }

    /// Rejects an attempt to bypass the tile view by accessing its entire reference.
    fn validate_window(&self) -> Result<(), ProgramError> {
        if self.tile.is_some() {
            return Err(TypeError::invalid("kernel helper tile views require a tile access").into());
        }
        Ok(())
    }

    /// Validates the requested write access before staging anything.
    fn validate_write(&self) -> Result<(), ProgramError> {
        if !self.writable {
            return Err(TypeError::invalid("kernel helper cannot write through a shared reference").into());
        }
        Ok(())
    }

    /// Validates a write to a whole window or a transformed view of one.
    fn validate_window_write(&self) -> Result<(), ProgramError> {
        self.validate_write()?;
        self.validate_window()
    }

    /// Checks the caller's tile declaration and resolves each staged index before a write.
    fn writable_tile<T: Type>(
        &self,
        indices: &[ProjectedValue<T, Tracer<C>>],
    ) -> Result<(Vec<usize>, Vec<Tracer<C>>), ProgramError>
    where
        Tracer<C>: ValueProjection<T>,
        ProjectedValue<T, Tracer<C>>: KernelStatementResult<C>,
    {
        self.validate_write()?;
        let Some((shape, _)) = &self.tile else {
            return Err(TypeError::invalid("kernel helper tile stores require a tile view").into());
        };
        let indices = indices
            .iter()
            .map(|index| kernel_output(self.context, index.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((shape.clone(), indices))
    }

    /// Checks the array projection and its trace before passing the underlying value into a memory operation.
    fn array(&self, value: &ArrayTracer<C>) -> Result<Tracer<C>, ProgramError> {
        kernel_output(self.context, value.clone())
    }
}

impl<C, Extension> KernelRead<ArrayTracer<C>> for KernelReference<'_, C>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
{
    #[inline]
    fn load(&self) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window()?;
        if self.boundary == BoundaryPolicy::Masked {
            return Err(TypeError::invalid("kernel helper cannot read a masked window without a fill").into());
        }

        kernel_input(self.context, self.view.read()?)
    }

    #[inline]
    fn load_or(&self, other: impl KernelFill) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window()?;
        kernel_input(self.context, self.context.masked_load_or(&self.view, other)?)
    }

    #[inline]
    fn load_where(&self, mask: &ArrayTracer<C>, other: impl KernelFill) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window()?;
        kernel_input(self.context, self.context.masked_load(&self.view, &self.array(mask)?, other)?)
    }

    #[inline]
    fn window_mask(&self) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window()?;
        kernel_input(self.context, self.context.window_mask(&self.view)?)
    }
}

impl<C, Extension, T: Type> TileRead<ArrayTracer<C>, ProjectedValue<T, Tracer<C>>> for KernelReference<'_, C>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
    Tracer<C>: ValueProjection<T>,
    ProjectedValue<T, Tracer<C>>: KernelStatementResult<C>,
{
    #[inline]
    fn tile_load(&self, indices: &[ProjectedValue<T, Tracer<C>>]) -> Result<ArrayTracer<C>, ProgramError> {
        let Some((shape, padding)) = &self.tile else {
            return Err(TypeError::invalid("kernel helper tile loads require a tile view").into());
        };
        let indices = indices
            .iter()
            .map(|index| kernel_output(self.context, index.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let padding = padding.as_ref().map(Padding);
        kernel_input(self.context, self.context.tile_load(&self.view, shape.clone(), &indices, padding)?)
    }
}

impl<C, Extension> KernelWrite<ArrayTracer<C>> for KernelReference<'_, C>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
{
    #[inline]
    fn store(&mut self, value: &ArrayTracer<C>) -> Result<(), ProgramError> {
        self.validate_window_write()?;
        self.view.write(&self.array(value)?)
    }

    #[inline]
    fn store_where(&mut self, value: &ArrayTracer<C>, mask: &ArrayTracer<C>) -> Result<(), ProgramError> {
        self.validate_window_write()?;
        self.context.masked_store(&self.view, &self.array(value)?, &self.array(mask)?)
    }

    #[inline]
    fn swap(&mut self, value: &ArrayTracer<C>) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window_write()?;
        kernel_input(self.context, self.view.swap(&self.array(value)?)?)
    }

    #[inline]
    fn swap_where(
        &mut self,
        value: &ArrayTracer<C>,
        mask: &ArrayTracer<C>,
        other: impl KernelFill,
    ) -> Result<ArrayTracer<C>, ProgramError> {
        self.validate_window_write()?;
        kernel_input(
            self.context,
            self.context.masked_swap(&self.view, &self.array(value)?, &self.array(mask)?, other)?,
        )
    }

    #[inline]
    fn accumulate(&mut self, value: &ArrayTracer<C>) -> Result<(), ProgramError> {
        self.validate_window_write()?;
        self.context.accumulate(&self.view, &self.array(value)?, self.boundary)
    }

    #[inline]
    fn atomic_accumulate(&mut self, value: &ArrayTracer<C>) -> Result<(), ProgramError> {
        self.validate_window_write()?;
        self.view.atomic_add_update(&self.array(value)?)
    }

    #[inline]
    fn atomic_accumulate_where(&mut self, value: &ArrayTracer<C>, mask: &ArrayTracer<C>) -> Result<(), ProgramError> {
        self.validate_window_write()?;
        self.context.masked_atomic_accumulate(&self.view, &self.array(value)?, &self.array(mask)?)
    }
}

impl<C, Extension, T: Type> TileWrite<ArrayTracer<C>, ProjectedValue<T, Tracer<C>>> for KernelReference<'_, C>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
    Tracer<C>: ValueProjection<T>,
    ProjectedValue<T, Tracer<C>>: KernelStatementResult<C>,
{
    #[inline]
    fn tile_store(
        &mut self,
        indices: &[ProjectedValue<T, Tracer<C>>],
        value: &ArrayTracer<C>,
    ) -> Result<(), ProgramError> {
        let (shape, indices) = self.writable_tile(indices)?;
        self.context.tile_store(&self.view, shape, &indices, &self.array(value)?)
    }

    #[inline]
    fn tile_atomic_accumulate(
        &mut self,
        indices: &[ProjectedValue<T, Tracer<C>>],
        value: &ArrayTracer<C>,
    ) -> Result<(), ProgramError> {
        let (shape, indices) = self.writable_tile(indices)?;
        self.context.tile_atomic_accumulate(&self.view, shape, &indices, &self.array(value)?)
    }

    #[inline]
    fn tile_reduce_sum(
        &mut self,
        indices: &[ProjectedValue<T, Tracer<C>>],
        value: &ArrayTracer<C>,
    ) -> Result<(), ProgramError> {
        let (shape, indices) = self.writable_tile(indices)?;
        self.context.tile_reduce_sum(&self.view, shape, &indices, &self.array(value)?)
    }
}

/// Projected array type shared by the handle and ordinary arguments of one function call.
type ArrayTracer<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Tile padding already evaluated by the caller. Each load still applies the referent's placement.
struct Padding<'o>(&'o Array);

impl KernelFill for Padding<'_> {
    #[inline]
    fn into_scalar(self, data_type: DataType) -> Result<Array, ProgramError> {
        let _ = data_type;
        Ok(self.0.clone())
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{Context, DimensionValue, EffectClass, REFERENCE_SWAP_OPERATION_NAME, ReferenceType, TracerState};

    use crate::authoring::kernel_dimension_input;
    use crate::authoring::tests::{TestContext, copy_call, vector_window};
    use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
    use crate::grids::{Grid, GridAxis};
    use crate::initialization::KernelInitializationError;
    use crate::memory::KernelMemoryError;
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Traces one operation through an exclusive handle to the three middle elements of a five-element vector.
    fn update<F>(function: F) -> KernelDefinition
    where
        F: FnOnce(&mut KernelReference<'_, TestContext>, &ArrayTracer<TestContext>) -> Result<(), ProgramError>,
    {
        let vector = ArrayType::new_static(DataType::I32, [5]);
        let parameter = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let view = references[0].slice_ranges(&[Some(1..4)])?;
            let mut target = KernelReference::new(context, &view, BoundaryPolicy::InBounds, true)?;
            let array = context.lift(ArrayIrValue::Array(Array::vector(vec![10i32, 20, 30])?))?;
            function(&mut target, &kernel_input(context, array)?)
        })
        .unwrap()
    }

    /// Traces an update on two-element windows, with one padded element in the final window.
    fn masked_update<F>(access: KernelParameterAccess, function: F) -> KernelDefinition
    where
        F: FnOnce(&mut KernelReference<'_, TestContext>, &ArrayTracer<TestContext>) -> Result<(), ProgramError>,
    {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(ArrayType::new_static(DataType::I32, [3]), access, vector_window(2, BoundaryPolicy::Masked))],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut destination = KernelReference::new(context, &references[0], BoundaryPolicy::Masked, true)?;
            let value = kernel_input(context, context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?)?;
            function(&mut destination, &value)
        })
        .unwrap()
    }

    /// Checks the updated elements and the untouched neighbors of the view.
    fn assert_update(definition: KernelDefinition, expected: [i32; 3]) {
        let input = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
        let [first, second, third] = expected;
        assert_eq!(
            definition.interpret(vec![input], 1),
            Ok(vec![Array::vector(vec![1i32, first, second, third, 5]).unwrap()]),
        );
    }

    /// Selects only the first and last elements of a three-element view.
    fn partial_mask(context: &TestContext) -> Result<ArrayTracer<TestContext>, ProgramError> {
        kernel_input(context, context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true])?))?)
    }

    #[test]
    fn test_kernel_reference_new() {
        let context = TestContext::new();
        let root = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 4])).into());
        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let row = ReferenceView::new(root.clone()).unwrap().dynamic_index(0, &index).unwrap();
        let selected = row.slice_ranges(&[Some(1..3)]).unwrap();
        let handle = KernelReference::new(&context, &selected, BoundaryPolicy::InBounds, true).unwrap();

        assert_eq!(handle.view.root(), &root);
        assert_eq!(handle.view, selected);
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_reference_new_rejects_non_references_and_tokens() {
        let context = TestContext::new();
        let array = context.input(ArrayType::scalar(DataType::I32).into());
        assert_eq!(
            KernelReference::new(&context, &array, BoundaryPolicy::InBounds, false).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("kernel memory access requires a reference but got `i32[]`"))),
        );

        let target = context.input(ReferenceType::new(ArrayType::scalar(DataType::I32)).into());
        let scratch = context.scratch::<i32>([], 4).unwrap();
        let token = context.async_copy(&target, &scratch).unwrap();
        assert_eq!(
            KernelReference::new(&context, &token, BoundaryPolicy::InBounds, false).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("kernel helper references require a physical element type"))),
        );
    }

    #[test]
    fn test_kernel_reference_new_rejects_foreign_and_poisoned_tracers() {
        let context = TestContext::new();
        let foreign = TestContext::new();
        let vector = ReferenceType::new(ArrayType::new_static(DataType::I32, [3]));
        let root = context.input(vector.clone().into());
        let index = foreign.input(ArrayType::scalar(DataType::I32).into());
        let selected = ReferenceView::new(root.clone()).unwrap().dynamic_index(0, &index).unwrap();

        assert_eq!(
            KernelReference::new(&foreign, &root, BoundaryPolicy::InBounds, false).map(|_| ()),
            Err(ProgramError::MismatchedProgramBuilders),
        );
        assert_eq!(
            KernelReference::new(&context, &selected, BoundaryPolicy::InBounds, false).map(|_| ()),
            Err(ProgramError::MismatchedProgramBuilders),
        );

        let poison = Tracer::new(context.clone(), TracerState::Poison, vector.into());
        assert_eq!(
            KernelReference::new(&context, &poison, BoundaryPolicy::InBounds, false).map(|_| ()),
            Err(ProgramError::PoisonedValue),
        );
    }

    #[test]
    fn test_kernel_reference_with_identity() {
        let context = TestContext::new();
        let vector = ReferenceType::new(ArrayType::new_static(DataType::I32, [4]));
        let first = context.input(vector.clone().into());
        let second = context.input(vector.into());
        let source = KernelReference::new(&context, &first, BoundaryPolicy::InBounds, false).unwrap().with_identity(2);
        let target = KernelReference::new(&context, &second, BoundaryPolicy::InBounds, true).unwrap().with_identity(3);
        assert_eq!(KernelReference::validate_aliases(&[&source, &target]), Ok(()));

        // Distinct nested input atoms can carry aliases of one outer parameter.
        let alias = target.with_identity(2);
        assert_eq!(
            KernelReference::validate_aliases(&[&source, &alias]),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel helper references must be statically disjoint when either is mutable",
            ))),
        );
    }

    #[test]
    fn test_kernel_reference_tiles() {
        let context = TestContext::new();
        let vector = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3])).into());
        let handle = KernelReference::new(&context, &vector, BoundaryPolicy::InBounds, true).unwrap();

        assert_eq!(
            handle.tiles([1, 2], None::<i32>).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("kernel helper tile shape must match the reference rank"))),
        );

        let mut handle = KernelReference::new(&context, &vector, BoundaryPolicy::InBounds, true).unwrap();
        let value = kernel_input(&context, context.input(ArrayType::new_static(DataType::I32, [3]).into())).unwrap();
        assert_eq!(
            handle.tile_load(std::slice::from_ref(&value)).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("kernel helper tile loads require a tile view"))),
        );
        assert_eq!(
            handle.tile_store(std::slice::from_ref(&value), &value),
            Err(ProgramError::Type(TypeError::invalid("kernel helper tile stores require a tile view"))),
        );

        let mut tiles = handle.tiles([3], None::<i32>).unwrap();
        let expected = Err(ProgramError::Type(TypeError::invalid("kernel helper tile views require a tile access")));
        assert_eq!(tiles.load().map(|_| ()), expected);
        assert_eq!(tiles.store(&value), expected);
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_reference_validate_aliases() {
        let context = TestContext::new();
        let matrix = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [2, 5])).into());
        let row = ReferenceView::new(matrix.clone()).unwrap().index(0, 1).unwrap();
        let left = row.slice_ranges(&[Some(0..3)]).unwrap().slice_ranges(&[Some(1..3)]).unwrap();
        let right = matrix.slice_ranges(&[None, Some(3..5)]).unwrap();
        let read = KernelReference::new(&context, &matrix, BoundaryPolicy::InBounds, false).unwrap();
        let shared = KernelReference::new(&context, &left, BoundaryPolicy::InBounds, false).unwrap();
        let first = KernelReference::new(&context, &left, BoundaryPolicy::InBounds, true).unwrap();
        let second = KernelReference::new(&context, &right, BoundaryPolicy::InBounds, true).unwrap();

        assert_eq!(KernelReference::validate_aliases(&[&read, &shared]), Ok(()));
        assert_eq!(KernelReference::validate_aliases(&[&first, &second]), Ok(()));
        assert_eq!(KernelReference::validate_aliases(&[&second, &shared]), Ok(()));

        let overlap = Err(ProgramError::Type(TypeError::invalid(
            "kernel helper references must be statically disjoint when either is mutable",
        )));
        assert_eq!(KernelReference::validate_aliases(&[&first, &second, &shared]), overlap);
        assert_eq!(KernelReference::validate_aliases(&[&read, &second]), overlap);

        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let row = ReferenceView::new(matrix).unwrap().dynamic_index(0, &index).unwrap();
        let dynamic = KernelReference::new(&context, &row, BoundaryPolicy::InBounds, false).unwrap();
        assert_eq!(KernelReference::validate_aliases(&[&dynamic, &first]), overlap);
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_reference_load() {
        let call = copy_call(ArrayType::scalar(DataType::I32));
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let source = KernelReference::new(context, &references[0], BoundaryPolicy::InBounds, false)?;
            let scratch = context.scratch::<i32>([], 4)?;
            let mut temporary = KernelReference::new(context, &scratch, BoundaryPolicy::InBounds, true)?;
            let mut destination = KernelReference::new(context, &references[1], BoundaryPolicy::InBounds, true)?;
            temporary.store(&source.load()?)?;
            destination.store(&temporary.load()?)
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]>, %1:ref<i32[]> .
                let %2:ref<i32[]> = scratch [alignment=4]
                    %3:i32[] = reference_read %0
                    () = reference_write %2 %3
                    %4:i32[] = reference_read %2
                    () = reference_write %1 %4
                in ()"
            },
        );

        let value = Array::scalar(23i32).unwrap();
        assert_eq!(definition.interpret(vec![value.clone()], 1), Ok(vec![value]));
    }

    #[test]
    fn test_kernel_reference_load_rejects_masked_reads() {
        let context = TestContext::new();
        let vector = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3])).into());
        let target = KernelReference::new(&context, &vector, BoundaryPolicy::Masked, false).unwrap();
        assert_eq!(
            target.load().map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("kernel helper cannot read a masked window without a fill"))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_reference_load_or() {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadOnly,
                    vector_window(2, BoundaryPolicy::Masked),
                ),
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                    vector_window(2, BoundaryPolicy::InBounds),
                ),
            ],
            vec![],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let source = KernelReference::new(context, &references[0], BoundaryPolicy::Masked, false)?;
            references[1].write(source.load_or(-7i32)?.value())
        })
        .unwrap();
        let input = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![Array::vector(vec![1i32, 2, 3, -7]).unwrap()]));
    }

    #[test]
    fn test_kernel_reference_load_where() {
        let definition = update(|target, _| {
            let selected = target.load_where(&partial_mask(target.context)?, -2i32)?;
            target.store(&selected)
        });
        assert_update(definition, [2, -2, 4]);
    }

    #[test]
    fn test_kernel_reference_window_mask() {
        let definition = masked_update(KernelParameterAccess::WriteOnly, |target, value| {
            let mask = target.window_mask()?;
            target.store_where(value, &mask)
        });
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
    }

    #[test]
    fn test_kernel_reference_tile_load() {
        let operation = copy_call(ArrayType::new_static(DataType::I32, [2]));
        let input = Array::vector(vec![4i32, 6]).unwrap();

        // The selected slice only contains the first element of the requested tile.
        let definition: KernelDefinition = KernelDefinition::trace(operation.clone(), |(references, _)| {
            let context = references[0].context();
            let slice = references[0].slice_ranges(&[Some(1..2)])?;
            let source =
                KernelReference::new(context, &slice, BoundaryPolicy::InBounds, false)?.tiles([2], Some(-3i32))?;
            let zero = kernel_input(context, context.lift(ArrayIrValue::Array(Array::scalar(0i32)?))?)?;
            references[1].write(source.tile_load(&[zero])?.value())
        })
        .unwrap();

        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![Array::vector(vec![6i32, -3]).unwrap()]));

        // The constant dimension proves that the unpadded tile fits without a runtime check.
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let source = KernelReference::new(context, &references[0], BoundaryPolicy::InBounds, false)?
                .tiles([2], None::<i32>)?;
            let zero =
                kernel_dimension_input(context, context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?)?;
            references[1].write(source.tile_load(&[zero])?.value())
        })
        .unwrap();

        assert!(!definition.body().effects().classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_kernel_reference_store() {
        let definition = update(|target, value| target.store(value));
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[5]> .
                let %1:i32[3] = const [10, 20, 30]
                    () = reference_write [transforms=[slice(axes=[1:4])]] %0 %1
                in ()"
            },
        );
        assert_update(definition, [10, 20, 30]);
    }

    #[test]
    fn test_kernel_reference_store_rejects_shared_and_forged_values() {
        let context = TestContext::new();
        let root = context.input(ReferenceType::new(ArrayType::scalar(DataType::I32)).into());
        let mut shared = KernelReference::new(&context, &root, BoundaryPolicy::InBounds, false).unwrap();
        let value = kernel_input(&context, context.input(ArrayType::scalar(DataType::I32).into())).unwrap();

        assert_eq!(
            shared.store(&value),
            Err(ProgramError::Type(TypeError::invalid("kernel helper cannot write through a shared reference"))),
        );

        let mut target = KernelReference::new(&context, &root, BoundaryPolicy::InBounds, true).unwrap();
        let forged = ProjectedValue::new(value.into_value(), ArrayType::scalar(DataType::F32));
        assert_eq!(
            target.store(&forged),
            Err(ProgramError::Type(TypeError::invalid("kernel helper result type does not match its staged value"))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_kernel_reference_store_where() {
        let definition = update(|target, value| {
            let mask = partial_mask(target.context)?;
            target.store_where(value, &mask)
        });
        assert_update(definition, [10, 3, 30]);
    }

    #[test]
    fn test_kernel_reference_swap() {
        let definition = update(|target, value| {
            let previous = target.swap(value)?;
            target.accumulate(&previous)
        });
        assert_update(definition, [12, 23, 34]);
    }

    #[test]
    fn test_kernel_reference_swap_masked_window() {
        let store = masked_update(KernelParameterAccess::WriteOnly, |target, value| {
            target.swap(value)?;
            Ok(())
        });
        assert_eq!(store.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));

        let read = masked_update(KernelParameterAccess::ReadWrite, |target, value| {
            let previous = target.swap(value)?;
            target.store(&previous)
        });

        assert_eq!(
            read.verify().unwrap_err(),
            KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_SWAP_OPERATION_NAME,
            }),
        );
    }

    #[test]
    fn test_kernel_reference_swap_where() {
        let definition = update(|target, value| {
            let mask = partial_mask(target.context)?;
            let previous = target.swap_where(value, &mask, -1i32)?;
            target.accumulate(&previous)
        });
        assert_update(definition, [12, 2, 34]);
    }

    #[test]
    fn test_kernel_reference_accumulate() {
        let definition = masked_update(KernelParameterAccess::ReadWrite, |target, value| target.accumulate(value));
        let input = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![Array::vector(vec![6i32, 9, 8]).unwrap()]));
    }

    #[test]
    fn test_kernel_reference_atomic_accumulate() {
        let definition = update(|target, value| target.atomic_accumulate(value));
        assert_update(definition, [12, 23, 34]);
    }

    #[test]
    fn test_kernel_reference_atomic_accumulate_where() {
        let definition = update(|target, value| {
            let mask = partial_mask(target.context)?;
            target.atomic_accumulate_where(value, &mask)
        });
        assert_update(definition, [12, 3, 34]);
    }

    #[test]
    fn test_kernel_reference_tile_store() {
        let vector = ArrayType::new_static(DataType::I32, [5]);
        let parameter = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let slice = references[0].slice_ranges(&[Some(1..4)])?;
            let mut tiles =
                KernelReference::new(context, &slice, BoundaryPolicy::InBounds, true)?.tiles([2], None::<i32>)?;
            let index = kernel_input(context, context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?)?;
            let value = kernel_input(context, context.lift(ArrayIrValue::Array(Array::vector(vec![10i32, 20])?))?)?;
            tiles.tile_store(&[index], &value)
        })
        .unwrap();

        assert_update(definition, [2, 3, 10]);
    }

    #[test]
    fn test_kernel_reference_tile_atomic_accumulate() {
        let definition = masked_update(KernelParameterAccess::ReadWrite, |target, value| {
            let context = target.context;
            let index = kernel_input(context, context.lift(ArrayIrValue::Array(Array::scalar(0i32)?))?)?;
            let mut tiles =
                KernelReference::new(context, &target.view, BoundaryPolicy::Masked, true)?.tiles([2], None::<i32>)?;
            tiles.tile_atomic_accumulate(&[index], value)
        });
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![2i32, 3, 4]).unwrap()], 2),
            Ok(vec![Array::vector(vec![7i32, 10, 9]).unwrap()]),
        );
    }
}
