//! Addressing, clipping and masking of global parameter windows in Tile IR.
//!
//! [Reference transforms](ryft_core::ArrayReferenceTransform) keep each surviving axis relative to its enclosing
//! window. Tile offsets move the origin within that view. Window masks account for padding and projected coordinates
//! before the address calculation checks the runtime extents of the original parameter.

use cutile_ir::ir::{PointerAttribute, ScalarType, Signedness};

use ryft_core::{
    ArrayIrOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex, AtomId, ComparisonDirection,
    DataType, DimensionOperation, Typed,
};
use ryft_kernels::{KERNEL_CALL_OPERATION_NAME, KernelOperation};

use crate::kernels::cutile::Error;
use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::tiles::{Value as TileValue, common_shape};

use super::{Expression, Lowering, PointerAccess, ScalarFacts, Value, element, signedness, unsupported, validate_tile};

/// Reason why an access cannot use a partition view in the [compiler report](ryft_kernels::KernelCompiler::report).
///
/// [`Self::Window`] concerns the grid mapping of a parameter, whose windows must all start at a multiple of their
/// shape. [`Self::Alignment`] concerns a slice that starts between two tiles of the array. [`Self::Padding`] follows
/// from Tile IR, whose tile extents are powers of two.
#[derive(Copy, Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(super) enum PartitionFailure {
    #[error("pointer loads were requested")]
    PointerLoads,

    #[error("the window of the parameter is not known to be aligned and inside the array")]
    Window,

    #[error("a reference index removes an axis")]
    IndexedAxis,

    #[error("the window has no complete tile")]
    IncompleteTile,

    #[error("the tile index is not known to select a complete tile")]
    Index,

    #[error("the window does not start at a multiple of the tile extent")]
    Alignment,

    #[error("the tile extents are not powers of two")]
    Padding,

    #[error("the operation needs a mask or an atomic or additive update")]
    Operation,
}

impl Value {
    /// Returns the window of the tile with the given `shape` at `offsets` relative to this window. Only the surviving
    /// axes move. The enclosing limits and the validity of any fixed coordinates still constrain the access. The caller
    /// provides the divisors of the new starts or the reason why the tile cannot use a partition view.
    pub(super) fn offset_window(
        &self,
        shape: &[usize],
        offsets: &[Self],
        partition: Result<Vec<usize>, PartitionFailure>,
    ) -> Result<Self, Error> {
        let Self::Reference { parameter, starts, limits, axes, fixed, validity, .. } = self else { unreachable!() };

        let mut offset_starts = Vec::with_capacity(starts.len());
        for (start, offset) in starts.iter().zip(offsets) {
            offset_starts.push(Expression::add(start.clone(), offset.expression()?.clone()));
        }

        Ok(Self::Reference {
            parameter: *parameter,
            starts: offset_starts,
            shape: shape.to_vec(),
            limits: limits.clone(),
            axes: axes.clone(),
            fixed: fixed.clone(),
            validity: validity.clone(),
            partition,
        })
    }
}

impl<E: CuTileExtension> ScalarFacts<'_, E> {
    /// Checks that each tile offset is a multiple of its extent and that the tile fits its enclosing window.
    /// Returns one divisor of the start of the tile per axis or the first condition that fails.
    pub(super) fn partition_tile(
        &self,
        base: &Value,
        shape: &[usize],
        offsets: &[AtomId],
    ) -> Result<Vec<usize>, PartitionFailure> {
        let Value::Reference { partition, shape: window, .. } = base else { unreachable!() };
        let mut divisors = partition.clone()?;
        for (divisor, ((&size, &width), &offset)) in divisors.iter_mut().zip(window.iter().zip(shape).zip(offsets)) {
            if width == 0 || size < width {
                return Err(PartitionFailure::IncompleteTile);
            }

            if !self.proves_offset(offset, width, size / width) {
                return Err(PartitionFailure::Index);
            }

            *divisor = greatest_common_divisor(*divisor, width);
        }

        Ok(divisors)
    }

    /// Checks that `offset` is the start of one of the first `count` tiles of extent `width`.
    fn proves_offset(&self, offset: AtomId, width: usize, count: usize) -> bool {
        let dimension = |id: AtomId| match self.region.atoms()[id.index()].r#type().into_owned() {
            ArrayIrType::Dimension(dimension) => dimension,
            _ => unreachable!(),
        };

        if let Some(start) = dimension(offset).extent() {
            return start / width < count && start.is_multiple_of(width);
        }

        // Staging folds the multiplication by the extent of a tile with a single element, whose offset is its index.
        let index = match self.producers[offset.index()].map(|product| (product.operation(), product.inputs())) {
            Some((
                KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Mul(_))),
                [index, scale],
            )) if dimension(*scale).extent() == Some(width) => *index,
            _ if width == 1 => offset,
            _ => return false,
        };

        let index_type = dimension(index);
        if index_type.maximum_extent().is_some_and(|maximum| maximum < count) {
            return true;
        }

        // A loop may visit only complete tiles even when the index type admits a masked tile. Check the lower bound as
        // well as the scalar range because clamping can raise the index to that bound.
        let Some(conversion) = self.producers[index.index()] else { return false };
        matches!(conversion.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)))
            && index_type.bounds().lower() < count
            && self.proves_extent(conversion.inputs()[0], &(0..=count - 1))
    }
}

impl Lowering {
    /// Normalizes a dynamic reference index relative to the current view. Widen before adding the extent once to
    /// negative indices. Selecting the addend first avoids overflowing on a large positive signed index. Unsigned
    /// indices, including `u64`, retain their full range until the upper clamp.
    fn dynamic_index(
        &mut self,
        operation: &'static str,
        index: &Expression,
        data_type: DataType,
        extent: usize,
    ) -> Result<TileValue, Error> {
        if extent == 0 {
            return Err(unsupported(operation, "cannot index an empty reference axis"));
        }

        let mut index = self.converted(operation, index, data_type, DataType::I64)?;
        if data_type.is_signed() {
            let zero = self.function.scalar(ScalarType::I64, 0)?;
            let size = self.function.scalar(ScalarType::I64, extent as u64)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, index, zero, Signedness::Signed)?;
            let shift = self.function.select(negative, size, zero)?;
            index = self.function.add(index, shift)?;
            index = self.function.maximum(index, zero, Signedness::Signed)?;
        }

        let last = self.function.scalar(ScalarType::I64, (extent - 1) as u64)?;
        self.function.minimum(index, last, signedness(data_type))
    }

    /// Consumes one binding per dynamic index in the order of the verified transform sequence.
    pub(super) fn apply_transforms(
        &mut self,
        operation: &'static str,
        reference: &mut Value,
        transforms: &[ArrayReferenceTransform],
        bindings: &[Value],
        types: &[ArrayIrType],
    ) -> Result<(), Error> {
        let mut bindings = bindings.iter().zip(types);
        for transform in transforms {
            self.charge(1)?;
            let Value::Reference { starts, shape, limits, axes, fixed, validity, partition, .. } = reference else {
                return Err(unsupported(operation, "expected a global reference"));
            };

            match transform {
                ArrayReferenceTransform::Index { axis, index } => {
                    if partition.is_ok() {
                        *partition = Err(PartitionFailure::IndexedAxis);
                    }

                    let relative = match index {
                        ArrayReferenceTransformIndex::Static(index) => Expression::dimension(*index),
                        ArrayReferenceTransformIndex::Dynamic => {
                            let Some((value, ArrayIrType::Array(r#type))) = bindings.next() else {
                                return Err(unsupported(
                                    operation,
                                    "dynamic reference index requires a scalar binding",
                                ));
                            };
                            Expression::Tile(self.dynamic_index(
                                operation,
                                value.expression()?,
                                r#type.data_type(),
                                shape[*axis],
                            )?)
                        }
                    };

                    let coordinate = Expression::add(starts.remove(*axis), relative);
                    let coordinate = Expression::Tile(self.emit(&coordinate)?);
                    validity.push(Expression::less_than(coordinate.clone(), limits.remove(*axis)));
                    fixed[axes.remove(*axis)] = Some(coordinate);
                    shape.remove(*axis);
                }
                ArrayReferenceTransform::Slice { axes: selections } => {
                    if selections.iter().any(|selection| selection.stride() != 1) {
                        return Err(unsupported(operation, "strided reference transforms are unsupported"));
                    }

                    // A verified slice lies inside its window, so only its alignment can change.
                    if let Ok(divisors) = partition {
                        for (divisor, selection) in divisors.iter_mut().zip(selections) {
                            *divisor = greatest_common_divisor(*divisor, selection.start());
                        }
                    }

                    for (axis, selection) in selections.iter().enumerate() {
                        let start = Expression::add(starts[axis].clone(), Expression::dimension(selection.start()));
                        starts[axis] = Expression::Tile(self.emit(&start)?);
                        let end = Expression::add(starts[axis].clone(), Expression::dimension(selection.size()));
                        let limit = Expression::minimum(limits[axis].clone(), end);
                        limits[axis] = Expression::Tile(self.emit(&limit)?);
                        shape[axis] = selection.size();
                    }
                }
            }
        }

        Ok(())
    }

    /// Returns the mask of the logical elements of an intermediate tile with the logical `shape`, which excludes its
    /// physical padding.
    pub(super) fn shape_mask(&mut self, shape: &[usize]) -> Result<Expression, Error> {
        let mut mask = None;
        for (axis, &extent) in shape.iter().enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let index = self.function.iota(dimensions[axis], ScalarType::I32)?;
            let index = self.function.reshape(index, &dimensions)?;
            let valid =
                Expression::less_than(Expression::Tile(index), Expression::Scalar(ScalarType::I32, extent as u64));
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
        }

        Ok(mask.unwrap_or(Expression::TRUE))
    }

    /// Returns the parameter of a global window, its global element indices along the physical parameter axes, and its
    /// validity mask, which excludes logical tile padding, elements beyond the enclosing window, and indexed axis
    /// coordinates outside their window. A window into a rank-0 parameter selects its only element, which is always
    /// valid.
    pub(super) fn window(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, Vec<Expression>, Expression), Error> {
        let Value::Reference { parameter, starts, shape, limits, axes, fixed, validity, .. } = reference else {
            unreachable!()
        };

        validate_tile(operation, shape)?;

        if fixed.is_empty() {
            return Ok((*parameter, vec![Expression::dimension(0)], Expression::TRUE));
        }

        let mut indices = fixed.clone();
        let mut mask = None;
        for (axis, ((&extent, start), limit)) in shape.iter().zip(starts).zip(limits).enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let local = self.function.iota(dimensions[axis], ScalarType::I64)?;
            let local = self.function.reshape(local, &dimensions)?;
            let start = self.emit(start)?;
            let index = Expression::Tile(self.function.add(start, local)?);
            let valid = Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(extent)),
                Expression::less_than(index.clone(), limit.clone()),
            );
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
            indices[axes[axis]] = Some(index);
        }

        for condition in validity {
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, condition.clone()),
                None => condition.clone(),
            });
        }

        Ok((*parameter, indices.into_iter().map(Option::unwrap).collect(), mask.unwrap_or(Expression::TRUE)))
    }

    /// Returns the parameter and global element indices of a global window together with the intersection of its
    /// validity mask with the explicit Boolean tile `mask`.
    pub(super) fn masked_window(
        &mut self,
        operation: &'static str,
        reference: &Value,
        mask: &Expression,
    ) -> Result<(usize, Vec<Expression>, TileValue), Error> {
        let (parameter, indices, validity) = self.window(operation, reference)?;
        self.record_access(operation, parameter, Err(PartitionFailure::Operation));
        let mask = if validity == Expression::TRUE { mask.clone() } else { Expression::and(validity, mask.clone()) };
        Ok((parameter, indices, self.emit(&mask)?))
    }

    /// Computes the parameter index, element pointers, and validity mask bounded by the runtime extents of `reference`
    /// once so read-modify-write and atomic updates do not emit address and bounds expressions twice.
    pub(super) fn window_pointers(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, TileValue, TileValue), Error> {
        let (parameter, indices, mask) = self.window(operation, reference)?;
        self.record_access(operation, parameter, Err(PartitionFailure::Operation));
        let indices = self.emit_all(&indices)?;
        let mask = self.emit(&mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        Ok((parameter, pointers, mask))
    }

    /// Appends the address arithmetic of an access to the elements of parameter `parameter` at `indices`, which has one
    /// index tile per physical axis. Returns one pointer per element and the intersection of `mask` with the elements
    /// whose indices lie inside the runtime extents of the parameter. The `i32` extents are sign-extended and compared
    /// as unsigned integers, so one comparison rejects negative and out-of-bounds indices.
    pub(super) fn element_pointers(
        &mut self,
        parameter: usize,
        indices: &[TileValue],
        mask: TileValue,
    ) -> Result<(TileValue, TileValue), Error> {
        if self.function.r#type(self.globals[parameter].pointer).pointer_attribute()
            == Some(PointerAttribute::Multicast)
        {
            return Err(unsupported(
                KERNEL_CALL_OPERATION_NAME,
                "multicast access requires complete aligned power-of-two tiles and partition views",
            ));
        }

        let mut shape = Vec::new();
        for &index in indices {
            shape = common_shape(&shape, self.function.shape(index)?)?;
        }

        let mut bounds = None;
        let mut offset = None;
        for (axis, &index) in indices.iter().enumerate() {
            let index = self.function.broadcast(index, &shape)?;
            let extent = self.globals[parameter].extents[axis];
            let extent = self.function.extend(extent, ScalarType::I64, Signedness::Signed)?;
            let inside = self.function.compare(ComparisonDirection::LessThan, index, extent, Signedness::Unsigned)?;
            bounds = Some(match bounds {
                Some(bounds) => self.function.and(bounds, inside)?,
                None => inside,
            });

            let stride = self.globals[parameter].strides[axis];
            let scaled = if stride == 1 {
                index
            } else {
                let stride = self.function.scalar(ScalarType::I64, stride as u64)?;
                self.function.multiply(index, stride)?
            };
            offset = Some(match offset {
                Some(offset) => self.function.add(offset, scaled)?,
                None => scaled,
            });
        }

        // Every parameter has at least one physical axis.
        let pointers = self.function.offset(self.globals[parameter].pointer, offset.unwrap())?;
        let mask = self.function.broadcast(mask, &shape)?;
        let mask = self.function.and(bounds.unwrap(), mask)?;
        Ok((pointers, mask))
    }

    /// Appends the load of the elements of parameter `parameter` at `indices` that `mask` selects. Every other element
    /// of the result is the corresponding element of `other`, or zero without it.
    fn gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: &Expression,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        let indices = self.emit_all(indices)?;
        let mask = self.emit(mask)?;
        let other = other.map(|other| self.emit(other)).transpose()?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        let padding = match other {
            Some(other) => other,
            None => self.function.scalar(element(operation, self.globals[parameter].data_type)?, 0)?,
        };
        self.function.load_pointers(pointers, mask, padding)
    }

    /// Appends the store of the elements of `value` that `mask` selects to parameter `parameter` at `indices`.
    pub(super) fn scatter(
        &mut self,
        parameter: usize,
        indices: &[Expression],
        value: &Expression,
        mask: &Expression,
    ) -> Result<(), Error> {
        let indices = self.emit_all(indices)?;
        let value = self.emit(value)?;
        let mask = self.emit(mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        self.function.store_pointers(pointers, value, mask)
    }

    /// Appends the load of the elements that `mask` selects and takes the corresponding element of `other` for every
    /// other element. Selecting explicitly preserves a non-uniform fallback tile.
    pub(super) fn masked_gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: TileValue,
        other: &Expression,
    ) -> Result<TileValue, Error> {
        let loaded = self.gather(operation, parameter, indices, &Expression::Tile(mask), None)?;
        let other = self.emit(other)?;
        self.function.select(mask, loaded, other)
    }

    /// Records whether an access to parameter `parameter` uses a partition view.
    fn record_access(&mut self, operation: &'static str, parameter: usize, outcome: Result<(), PartitionFailure>) {
        let instruction = self.instruction;
        let access = &mut self.globals[parameter].access;
        if !matches!(access, Some(Err(_))) {
            *access = Some(outcome.map_err(|failure| PointerAccess { operation, instruction, failure }));
        }
    }

    /// Returns an unpadded partition and its tile coordinates for complete accesses. The start is a non-negative
    /// multiple of the tile extent and cannot exceed the signed `i32` parameter extent. Returns [`None`] for a rank-0
    /// parameter, which has no tile coordinates.
    pub(super) fn partition(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<Option<(TileValue, Vec<TileValue>)>, Error> {
        let Value::Reference { parameter, starts, shape, fixed, partition, .. } = reference else { unreachable!() };
        let outcome = match partition {
            Err(failure) => Err(*failure),
            Ok(_) if !shape.iter().all(|extent| extent.is_power_of_two()) => Err(PartitionFailure::Padding),
            Ok(divisors) if divisors.iter().zip(shape).any(|(divisor, extent)| !divisor.is_multiple_of(*extent)) => {
                Err(PartitionFailure::Alignment)
            }
            Ok(_) => Ok(()),
        };

        self.record_access(operation, *parameter, outcome);

        if outcome.is_err() || fixed.is_empty() {
            return Ok(None);
        }

        validate_tile(operation, shape)?;

        let global = &self.globals[*parameter];
        let dimensions = shape.iter().map(|&extent| extent as i32).collect::<Vec<_>>();
        let view = self.function.partition_view(global.view, &dimensions, None)?;
        let mut indices = Vec::with_capacity(dimensions.len());
        for (start, &dimension) in starts.iter().zip(&dimensions) {
            let start = self.emit(start)?;
            let start = self.function.truncate(start, ScalarType::I32)?;
            indices.push(if dimension == 1 {
                start
            } else {
                let width = self.function.scalar(ScalarType::I32, dimension as u64)?;
                self.function.integer_divide(start, width, Signedness::Unsigned)?
            });
        }

        Ok(Some((view, indices)))
    }

    /// Appends the load of a clipped global window, whose invalid elements are those of `other`, or zero without it.
    pub(super) fn read(
        &mut self,
        operation: &'static str,
        reference: &Value,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        if let Some((view, indices)) = self.partition(operation, reference)? {
            return self.function.load(view, &indices);
        }

        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, partition: Ok(_), .. } if fixed.is_empty()) {
            // A rank-0 parameter has one physical element, which is the only tile of a partition view with one element
            // per tile.
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            let element = self.function.load(view, &[index])?;
            return self.function.reshape(element, &[]);
        }

        self.gather(operation, parameter, &indices, &mask, other)
    }

    /// Appends the store of `value` to the valid elements of a global window.
    pub(super) fn write(
        &mut self,
        operation: &'static str,
        reference: &Value,
        value: &Expression,
    ) -> Result<(), Error> {
        if let Some((view, indices)) = self.partition(operation, reference)? {
            let value = self.emit(value)?;
            return self.function.store(view, &indices, value);
        }

        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let value = self.emit(value)?;
            let element = self.function.reshape(value, &[1])?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            return self.function.store(view, &[index], element);
        }

        self.scatter(parameter, &indices, value, &mask)
    }
}

/// Returns the greatest common divisor of `left` and `right`. Every number divides zero, so a window that starts at
/// zero places no constraint on its tiles.
fn greatest_common_divisor(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrValue, ArraySliceAxis, ArrayType, DimensionBounds, DimensionFromScalarOperation, DimensionType,
        Placeholder, ProgramBuilder, ReferenceReadOperation, ReferenceWriteOperation, Typed,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, KernelCallOperation, KernelDefinition, KernelOperation, KernelParameter,
        KernelParameterAccess, KernelSchedule, TileStoreOperation,
    };
    use ryft_macros::kernel;

    use crate::kernels::cutile::lowering::lower;
    use crate::kernels::cutile::lowering::tests::{UNCHECKED_INDEX, empty_lowering, lowered, rejection};
    use crate::kernels::cutile::tests::cache_update;
    use crate::kernels::cutile::tiles::tile;
    use crate::kernels::cutile::{Options, Target};

    use super::*;

    #[test]
    fn test_value_offset_window() {
        let fixed = Expression::dimension(4);
        let valid = Expression::less_than(fixed.clone(), Expression::dimension(5));
        let window = Value::Reference {
            parameter: 1,
            starts: vec![Expression::dimension(2)],
            shape: vec![7],
            limits: vec![Expression::dimension(9)],
            axes: vec![1],
            fixed: vec![Some(fixed.clone()), None],
            validity: vec![valid.clone()],
            partition: Err(PartitionFailure::Window),
        };

        let offset = Value::Expression(Expression::dimension(6));
        assert_eq!(
            window.offset_window(&[3], &[offset], Err(PartitionFailure::Index)).unwrap(),
            Value::Reference {
                parameter: 1,
                starts: vec![Expression::add(Expression::dimension(2), Expression::dimension(6))],
                shape: vec![3],
                limits: vec![Expression::dimension(9)],
                axes: vec![1],
                fixed: vec![Some(fixed), None],
                validity: vec![valid],
                partition: Err(PartitionFailure::Index),
            },
        );
    }

    #[test]
    fn test_scalar_facts_partition_tile() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            let mut total = zeros::<f32>([2, 2]);
            for column in 0..2 {
                total += tiles.load([0, column]);
            }
            output.store(total);
        }

        // The same induction visits two full tiles, a partial tile or a completely masked tile. Only the first case may
        // use a partition load. In particular, divisibility alone would admit the last case.
        for (width, expected) in
            [(4, vec![2f32, 4.0, 10.0, 12.0]), (3, vec![2.0, 8.0, 8.0, 11.0]), (2, vec![7.0, 8.0, 9.0, 10.0])]
        {
            let input = Array::matrix(2, width, (0..2 * width).map(|index| index as f32).collect()).unwrap();
            let definition = sum::definition(&input.r#type()).unwrap();
            let expected = Array::matrix(2, 2, expected).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), usize::from(width == 4));
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), usize::from(width != 4));
            assert_eq!(module.text().matches(" = store_view_tko ").count(), 1);
        }
    }

    #[test]
    fn test_scalar_facts_partition_tile_rank() {
        #[kernel(crate = "ryft_kernels", grid(group = 2, head = 3))]
        fn copy(
            #[input(data_type = F32, rank = 3)] keys: &Array,
            #[input(data_type = F32, rank = 4)] values: &Array,
            #[output(data_type = F32, shape = [4, 3, 4], block = [2, 1, 4], index = [group, head, 0])] key: &mut Array,
            #[output(data_type = F32, shape = [4, 3, 1, 4], block = [2, 1, 1, 4], index = [group, head, 0, 0])]
            value: &mut Array,
        ) {
            let key_tiles = keys.tiles([2, 1, 4]).pad(-1.0);
            let value_tiles = values.tiles([2, 1, 1, 4]).pad(-1.0);
            key.store(key_tiles.load([group, head, 1]));
            value.store(value_tiles.load([group, head, 1, 0]));
        }

        // The grid also selects the heads, whose tiles have one element. The last tile of the narrow keys is partial.
        // Without a second position, the tile of the values is completely masked.
        for (width, positions, views) in [(8, 2, 2), (6, 2, 1), (8, 1, 1)] {
            let keys = (0..12 * width).map(|index| index as f32).collect::<Vec<_>>();
            let values = (0..48 * positions).map(|index| index as f32).collect::<Vec<_>>();
            let key = (0..48).map(|index| (index / 4 * width + 4 + index % 4, index % 4 + 4 < width));
            let key = key.map(|(index, valid)| if valid { index as f32 } else { -1.0 }).collect::<Vec<_>>();
            let value = (0..48).map(|index| ((index / 4 * positions + 1) * 4 + index % 4) as f32);
            let value = value.map(|value| if positions == 2 { value } else { -1.0 }).collect::<Vec<_>>();

            let types = [vec![4, 3, width], vec![4, 3, positions, 4], vec![4, 3, 4], vec![4, 3, 1, 4]]
                .map(|shape| ArrayType::new_static(DataType::F32, shape));
            let definition = copy::definition(&types[0], &types[1]).unwrap();
            let mut inputs = types
                .into_iter()
                .zip([keys, values, key, value])
                .map(|(r#type, elements)| Array::from_elements(r#type, &elements).unwrap())
                .collect::<Vec<_>>();
            let outputs = inputs.split_off(2);
            assert_eq!(definition.interpret(inputs, 6), Ok(outputs));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), views);
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 2 - views);
            assert_eq!(module.text().matches(" = store_view_tko ").count(), 2);
        }
    }

    #[test]
    fn test_scalar_facts_partition_tile_single_element() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [1, 2])] output: &mut Array,
        ) {
            let rows = input.tiles([1, 2]).pad(7.0);
            let mut total = zeros::<f32>([1, 2]);
            for row in 0..3 {
                total += rows.load([row, 0]);
            }
            output.store(total);
        }

        // Each tile spans one row, so its start is the loop index. The shorter array needs padding on the last load.
        for (height, expected) in [(3, vec![6f32, 9.0]), (2, vec![9.0, 11.0])] {
            let input = Array::matrix(height, 2, (0..2 * height).map(|index| index as f32).collect()).unwrap();
            let definition = sum::definition(&input.r#type()).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::matrix(1, 2, expected).unwrap()]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), usize::from(height == 3));
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), usize::from(height != 3));
        }
    }

    #[test]
    fn test_scalar_facts_partition_tile_table() {
        #[kernel(crate = "ryft_kernels")]
        fn select(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = U8, rank = 0)] row: &Array,
            #[output(data_type = F32, shape = [1, 2])] output: &mut Array,
        ) {
            let rows = input.tiles([1, 2]).pad(7.0);
            output.store(rows.load([row.load(), 0]));
        }

        // Every `U8` selects a row in the first array. The second array has one fewer row.
        for height in [256, 255] {
            let input = Array::matrix(height, 2, (0..2 * height).map(|index| index as f32).collect()).unwrap();
            let definition = select::definition(&input.r#type(), &ArrayType::scalar(DataType::U8)).unwrap();
            let expected = if height == 256 { vec![510f32, 511.0] } else { vec![7.0, 7.0] };
            let inputs = vec![input, Array::scalar(255u8).unwrap()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::matrix(1, 2, expected).unwrap()]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), if height == 256 { 2 } else { 1 });
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), usize::from(height != 256));
        }
    }

    #[test]
    fn test_scalar_facts_partition_tile_regions() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = I64, rank = 0)] index: &Array,
            #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            let skipped = index.load();
            let mut total = zeros::<f32>([2, 2]);
            for row in 0..2 {
                for column in 0..2 {
                    if column != skipped {
                        if row != skipped {
                            total += tiles.load([row, column]);
                        }
                    } else {
                        total += tiles.load([0, row * 2 + column]);
                    }
                }
            }
            output.store(total);
        }

        // The first load uses both loop indices inside nested branches. The second combines them into a single column
        // index that can reach the fourth tile. Only the widest array has four complete tiles per row.
        for (width, views, expected) in [
            (8, 2, vec![22f32, 25.0, 46.0, 49.0]),
            (7, 1, vec![20.0, 23.0, 41.0, 44.0]),
            (3, 0, vec![15.0, 15.0, 21.0, 18.0]),
        ] {
            let input = Array::matrix(4, width, (0..4 * width).map(|index| index as f32).collect()).unwrap();
            let definition = sum::definition(&input.r#type(), &ArrayType::scalar(DataType::I64)).unwrap();
            let output = Array::matrix(2, 2, expected).unwrap();
            assert_eq!(definition.interpret(vec![input, Array::scalar(0i64).unwrap()], 1), Ok(vec![output]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), 1 + views);
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 2 - views);
        }

        #[kernel(crate = "ryft_kernels")]
        fn advance(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            let mut total = zeros::<f32>([2, 2]);
            for start in 0..2 {
                let mut column = start;
                for step in 0..3 {
                    total += tiles.load([0, column]);
                    column += 1;
                }
            }
            output.store(total);
        }

        // The inner loop changes the column, so the range from outside says nothing about its later iterations.
        let definition = advance::definition(&ArrayType::new_static(DataType::F32, [2, 4])).unwrap();
        assert_eq!(rejection(&definition), ("dimension_from_scalar", UNCHECKED_INDEX.to_owned()));
    }

    #[test]
    fn test_scalar_facts_partition_tile_store() {
        #[kernel(crate = "ryft_kernels")]
        fn replace(
            #[input(data_type = I32, rank = 2)] tile: &Array,
            #[inout(data_type = I32, rank = 2)] target: &mut Array,
        ) {
            let destination = target.tiles([2, 2]);
            destination.store([0, 1], tile.load());
        }

        let tile = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        for (width, expected) in
            [(4, vec![0i32, 0, 1, 2, 0, 0, 3, 4]), (3, vec![0, 0, 1, 0, 0, 3]), (2, vec![0, 0, 0, 0])]
        {
            let target = Array::matrix(2, width, vec![0i32; 2 * width]).unwrap();
            let definition = replace::definition(&tile.r#type(), &target.r#type()).unwrap();
            let expected = Array::matrix(2, width, expected).unwrap();
            assert_eq!(definition.interpret(vec![tile.clone(), target], 1), Ok(vec![expected]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = store_view_tko ").count(), usize::from(width == 4));
            assert_eq!(module.text().matches(" = store_ptr_tko ").count(), usize::from(width != 4));
        }
    }

    #[test]
    fn test_scalar_facts_proves_offset_clamped_index() {
        let array = ArrayType::new_static(DataType::I32, [2]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(call.body_input_types()[0].clone());
        let zero = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i64).unwrap()));
        let bounds = DimensionBounds::new(2, Some(4)).unwrap();
        let decode = DimensionFromScalarOperation::new(DimensionType::new("index", bounds));
        let start = builder
            .add_instruction(ArrayIrOperation::DimensionFromScalar(decode), vec![], vec![zero], None)
            .unwrap()[0];

        let tile = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![7i32]).unwrap()));
        let store = TileStoreOperation::new(vec![1], BoundaryPolicy::Masked).unwrap();
        builder.add_instruction(store, vec![], vec![destination, start, tile], None).unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();

        // The scalar alone would select the first element. Clamping raises it to two, so the store must stay masked.
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_clamped_indices(true);
        let module = lower(&kernel, Target::new(10, 0).unwrap(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.text().matches(" = store_ptr_tko ").count(), 1);
        assert_eq!(module.text().matches(" = store_view_tko ").count(), 0);
    }

    #[test]
    fn test_lowering_dynamic_index() {
        // The second block has a padded row. Both blocks have a padded column at the end of the slice. Removing both
        // axes must retain each coordinate's validity.
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn selected(
            #[input(data_type = I32, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
            #[input(data_type = I64, rank = 0)] row: &Array,
            #[input(data_type = U64, rank = 0)] column: &Array,
            #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] mask: &mut Array,
        ) {
            let view = input.slice([.., 1..3]).dynamic_index(0, row.load()).dynamic_index(0, column.load());
            mask.index(0, 0).store(view.window_mask());
        }

        let input = Array::matrix(3, 2, (1i32..=6).collect()).unwrap();
        let definition =
            selected::definition(&input.r#type(), &ArrayType::scalar(DataType::I64), &ArrayType::scalar(DataType::U64))
                .unwrap();

        for (row, column, mask) in [
            (i64::MIN, 0, [true, true]),
            (-2, 0, [true, true]),
            (-1, 0, [true, false]),
            (0, 0, [true, true]),
            (1, 0, [true, false]),
            (i64::MAX, 0, [true, false]),
            (0, 1, [false, false]),
            (0, 1 << 32, [false, false]),
            (0, 1 << 63, [false, false]),
            (0, u64::MAX, [false, false]),
        ] {
            let inputs = vec![input.clone(), Array::scalar(row).unwrap(), Array::scalar(column).unwrap()];
            let expected = Array::vector(mask.to_vec()).unwrap();
            assert_eq!(definition.interpret(inputs, 2), Ok(vec![expected]));
        }

        // Both coordinates are clamped relative to the slice. Compare their absolute positions with the clipped limits
        // and store the conjunction, even after indexing has removed both axes.
        let module = lowered(&definition);
        assert_eq!(module.grid(), [2, 1, 1]);
        assert_eq!(
            module.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<i64>>, %6: tile<i32>, %7: tile<i32>, %8: tile<ptr<i64>>, \
                      %9: tile<i32>, %10: tile<i32>, %11: tile<ptr<i1>>, %12: tile<i32>, %13: tile<i32>) {
                    %14 = make_token : token
                    %15 = assume div_by<2>, %12 : tile<i32>
                    %16 = assume bounded<0, ?>, %6 : tile<i32>
                    %17 = assume div_by<16>, %5 : tile<ptr<i64>>
                    %18 = make_tensor_view %17, shape = [%16], strides = [1] : tile<i32> -> \
                        tensor_view<?xi64, strides=[1]>
                    %19 = assume bounded<0, ?>, %9 : tile<i32>
                    %20 = assume div_by<16>, %8 : tile<ptr<i64>>
                    %21 = make_tensor_view %20, shape = [%19], strides = [1] : tile<i32> -> \
                        tensor_view<?xi64, strides=[1]>
                    %22 = assume bounded<0, ?>, %15 : tile<i32>
                    %23 = assume div_by<2>, %22 : tile<i32>
                    %24 = assume div_by<16>, %11 : tile<ptr<i1>>
                    %25, %26, %27 = get_tile_block_id : tile<i32>
                    %28 = exti %25 signed : tile<i32> -> tile<i64>
                    %29 = constant <i64: 2> : tile<i64>
                    %30 = remi %28, %29 signed : tile<i64>
                    %31 = constant <i64: 0> : tile<i64>
                    %32 = cmpi less_than %30, %31, signed : tile<i64> -> tile<i1>
                    %33 = constant <i1: 0> : tile<i1>
                    %34 = xori %32, %33 : tile<i1>
                    %35 = cmpi not_equal %30, %31, signed : tile<i64> -> tile<i1>
                    %36 = andi %34, %35 : tile<i1>
                    %37 = addi %30, %29 : tile<i64>
                    %38 = select %36, %37, %30 : tile<i1>, tile<i64>
                    %39 = constant <i64: 2> : tile<i64>
                    %40 = muli %38, %39 : tile<i64>
                    %41 = constant <i64: 1> : tile<i64>
                    %42 = muli %38, %41 : tile<i64>
                    %43 = constant <i32: 0> : tile<i32>
                    %44 = make_partition_view %18 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %45, %46 = load_view_tko weak %44[%43] token = %14 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %47 = join_tokens %14, %46 : token
                    %48 = reshape %45 : tile<1xi64> -> tile<i64>
                    %49 = constant <i32: 0> : tile<i32>
                    %50 = make_partition_view %21 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %51, %52 = load_view_tko weak %50[%49] token = %14 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %53 = join_tokens %47, %52 : token
                    %54 = reshape %51 : tile<1xi64> -> tile<i64>
                    %55 = constant <i64: 0> : tile<i64>
                    %56 = addi %40, %55 : tile<i64>
                    %57 = constant <i64: 2> : tile<i64>
                    %58 = addi %40, %57 : tile<i64>
                    %59 = constant <i64: 3> : tile<i64>
                    %60 = mini %58, %59 signed : tile<i64>
                    %61 = constant <i64: 2> : tile<i64>
                    %62 = addi %56, %61 : tile<i64>
                    %63 = mini %60, %62 signed : tile<i64>
                    %64 = constant <i64: 0> : tile<i64>
                    %65 = constant <i64: 1> : tile<i64>
                    %66 = addi %64, %65 : tile<i64>
                    %67 = constant <i64: 0> : tile<i64>
                    %68 = constant <i64: 3> : tile<i64>
                    %69 = addi %67, %68 : tile<i64>
                    %70 = constant <i64: 2> : tile<i64>
                    %71 = mini %69, %70 signed : tile<i64>
                    %72 = constant <i64: 2> : tile<i64>
                    %73 = addi %66, %72 : tile<i64>
                    %74 = mini %71, %73 signed : tile<i64>
                    %75 = constant <i64: 0> : tile<i64>
                    %76 = constant <i64: 2> : tile<i64>
                    %77 = cmpi less_than %48, %75, signed : tile<i64> -> tile<i1>
                    %78 = select %77, %76, %75 : tile<i1>, tile<i64>
                    %79 = addi %48, %78 : tile<i64>
                    %80 = maxi %79, %75 signed : tile<i64>
                    %81 = constant <i64: 1> : tile<i64>
                    %82 = mini %80, %81 signed : tile<i64>
                    %83 = addi %56, %82 : tile<i64>
                    %84 = constant <i64: 1> : tile<i64>
                    %85 = mini %54, %84 unsigned : tile<i64>
                    %86 = addi %66, %85 : tile<i64>
                    %87 = cmpi less_than %83, %63, signed : tile<i64> -> tile<i1>
                    %88 = cmpi less_than %86, %74, signed : tile<i64> -> tile<i1>
                    %89 = andi %87, %88 : tile<i1>
                    %90 = constant <i64: 0> : tile<i64>
                    %91 = addi %42, %90 : tile<i64>
                    %92 = constant <i64: 1> : tile<i64>
                    %93 = addi %42, %92 : tile<i64>
                    %94 = cmpi less_than %91, %93, signed : tile<i64> -> tile<i1>
                    %95 = exti %23 signed : tile<i32> -> tile<i64>
                    %96 = cmpi less_than %91, %95, unsigned : tile<i64> -> tile<i1>
                    %97 = offset %24, %91 : tile<ptr<i1>>, tile<i64> -> tile<ptr<i1>>
                    %98 = andi %96, %94 : tile<i1>
                    %99 = store_ptr_tko weak %97, %89, %98 token=%53 : tile<ptr<i1>>, tile<i1>, tile<i1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_dynamic_index_cache_update() {
        let update = cache_update();
        let values = Array::vector(vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let initial = Array::matrix(3, 6, (10..28).collect::<Vec<i32>>()).unwrap();
        for (row, position) in [(1, 1), (-1, 2), (-3, 0), (-100, 0), (100, 2), (i32::MIN, 0), (i32::MAX, 2)] {
            let mut expected = initial.elements::<i32>().unwrap();
            expected[position * 6..position * 6 + 6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
            let inputs = vec![Array::scalar(row).unwrap(), values.clone(), initial.clone()];
            assert_eq!(update.interpret(inputs, 1), Ok(vec![Array::matrix(3, 6, expected).unwrap()]));
        }
        let module = lowered(&update);
        assert_eq!(module.grid(), [1, 1, 1]);

        // Each of the two source loads precedes its clipped destination store. The first view holds the row index,
        // which every store clamps. The first tile of the values is complete and the second one is not.
        let operations = module
            .text()
            .lines()
            .filter_map(|line| line.split_once(" = ")?.1.split_whitespace().next())
            .filter(|name| matches!(*name, "load_view_tko" | "load_ptr_tko" | "maxi" | "mini" | "store_ptr_tko"))
            .collect::<Vec<_>>();
        let store = ["maxi", "mini", "store_ptr_tko"];
        let expected = [&["load_view_tko", "load_view_tko"][..], &store, &["load_ptr_tko"], &store].concat();
        assert_eq!(operations, expected);
        let batch = update.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
        assert_eq!(lowered(&batch).grid(), [2, 1, 1]);
    }

    #[test]
    fn test_lowering_apply_transforms() {
        let mut lowering = empty_lowering(10);
        let window = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(8)],
            shape: vec![4],
            limits: vec![Expression::dimension(12)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
            partition: Err(PartitionFailure::Window),
        };

        // The slice materializes its start and limit once. Indexing removes the axis and retains its validity.
        let mut reference = window.clone();
        lowering
            .apply_transforms(
                "reference_read",
                &mut reference,
                &[ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }],
                &[],
                &[],
            )
            .unwrap();

        let Value::Reference { starts, shape, limits, .. } = &reference else { unreachable!() };
        let (Expression::Tile(start), Expression::Tile(limit)) = (&starts[0], &limits[0]) else { unreachable!() };
        let (start, limit) = (*start, *limit);
        assert_eq!(shape, &[2]);
        assert_eq!(lowering.function.r#type(start), &tile(&[], ScalarType::I64));
        assert_eq!(lowering.function.r#type(limit), &tile(&[], ScalarType::I64));

        lowering
            .apply_transforms(
                "reference_read",
                &mut reference,
                &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }],
                &[],
                &[],
            )
            .unwrap();

        let Value::Reference { starts, shape, limits, axes, fixed, validity, .. } = &reference else { unreachable!() };
        assert_eq!((starts.len(), shape.len(), limits.len(), axes.len()), (0, 0, 0, 0));
        let [Some(Expression::Tile(coordinate))] = fixed.as_slice() else { unreachable!() };
        let coordinate = *coordinate;
        assert_eq!(lowering.function.r#type(coordinate), &tile(&[], ScalarType::I64));
        assert_eq!(validity, &[Expression::less_than(Expression::Tile(coordinate), Expression::Tile(limit))]);
        assert_eq!(lowering.remaining, 8);

        for (transform, expected) in [
            (
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                "dynamic reference index requires a scalar binding",
            ),
            (
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 2)] },
                "strided reference transforms are unsupported",
            ),
        ] {
            let mut reference = window.clone();
            assert!(matches!(
                lowering.apply_transforms("reference_read", &mut reference, &[transform], &[], &[]),
                Err(Error::Unsupported { operation: "reference_read", reason }) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_lowering_shape_mask() {
        let mut lowering = empty_lowering(10);
        assert_eq!(lowering.shape_mask(&[]).unwrap(), Expression::TRUE);

        // Each axis compares one `i32` iota over its physical extent, reshaped along that axis, with its logical
        // extent.
        let mask = lowering.shape_mask(&[2, 3]).unwrap();
        let Expression::And(rows, columns) = &mask else { unreachable!() };
        let (Expression::LessThan(rows, _), Expression::LessThan(columns, _)) = (rows.as_ref(), columns.as_ref())
        else {
            unreachable!()
        };
        let (Expression::Tile(rows), Expression::Tile(columns)) = (rows.as_ref(), columns.as_ref()) else {
            unreachable!()
        };

        let (rows, columns) = (*rows, *columns);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(rows), Expression::Scalar(ScalarType::I32, 2)),
                Expression::less_than(Expression::Tile(columns), Expression::Scalar(ScalarType::I32, 3)),
            ),
        );
        assert_eq!(lowering.function.r#type(rows), &tile(&[2, 1], ScalarType::I32));
        assert_eq!(lowering.function.r#type(columns), &tile(&[1, 4], ScalarType::I32));
    }

    #[test]
    fn test_lowering_window() {
        let mut lowering = empty_lowering(10);
        let reference = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(16)],
            shape: vec![3],
            limits: vec![Expression::dimension(18)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
            partition: Err(PartitionFailure::Window),
        };

        let (parameter, indices, mask) = lowering.window("reference_read", &reference).unwrap();
        assert_eq!(parameter, 0);
        let [Expression::Tile(index)] = indices.as_slice() else { unreachable!() };
        let Expression::And(local, _) = &mask else { unreachable!() };
        let Expression::LessThan(local, _) = local.as_ref() else { unreachable!() };
        let Expression::Tile(local) = local.as_ref() else { unreachable!() };

        let (index, local) = (*index, *local);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(3)),
                Expression::less_than(Expression::Tile(index), Expression::dimension(18)),
            ),
        );
        assert_eq!(lowering.function.r#type(local), &tile(&[4], ScalarType::I64));
        assert_eq!(lowering.function.r#type(index), &tile(&[4], ScalarType::I64));
    }

    #[test]
    fn test_lowering_partition() {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn sum(
            #[input(data_type = F32, rank = 2, block = [2, 4], index = [row, 0])] input: &Array,
            #[output(data_type = F32, shape = [4, 2], block = [2, 2], index = [row, 0])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            output.store(tiles.load([0, 1]) + input.slice([.., 1..3]).load() + input.slice([.., 2..4]).load());
        }

        // The second column tile is always inside the mapped window. The first slice has the same shape but starts
        // halfway through the first tile and must keep its original element coordinates. The second slice is a tile.
        let input = Array::matrix(4, 4, (0..16).map(|i| i as f32).collect()).unwrap();
        let definition = sum::definition(&input.r#type()).unwrap();
        let expected = Array::matrix(4, 2, vec![5f32, 8.0, 17.0, 20.0, 29.0, 32.0, 41.0, 44.0]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![expected]));

        let module = lowered(&definition);
        assert_eq!(module.text().matches(" = load_view_tko ").count(), 2);
        assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 1);
    }

    #[test]
    fn test_lowering_read_indexed_reference() {
        // The read fixes coordinate 3 of the first axis once and reads two elements from coordinate 8 of the second.
        let input = ArrayType::new_static(DataType::F32, [4, 10]);
        let output = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let read = ReferenceReadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(3) },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(8, 2, 1)] },
        ]);
        let value = builder.add_instruction(read, vec![], vec![inputs[0]], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
            .unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, %4: \
                      tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>) {
                    %8 = make_token : token
                    %9 = assume div_by<4>, %1 : tile<i32>
                    %10 = assume div_by<2>, %2 : tile<i32>
                    %11 = assume div_by<2>, %6 : tile<i32>
                    %12 = assume bounded<0, ?>, %9 : tile<i32>
                    %13 = assume div_by<4>, %12 : tile<i32>
                    %14 = assume bounded<0, ?>, %10 : tile<i32>
                    %15 = assume div_by<2>, %14 : tile<i32>
                    %16 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %17 = assume bounded<0, ?>, %11 : tile<i32>
                    %18 = assume div_by<2>, %17 : tile<i32>
                    %19 = assume div_by<16>, %5 : tile<ptr<f32>>
                    %20 = make_tensor_view %19, shape = [%18], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 3> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = constant <i64: 0> : tile<i64>
                    %25 = constant <i64: 8> : tile<i64>
                    %26 = addi %24, %25 : tile<i64>
                    %27 = constant <i64: 0> : tile<i64>
                    %28 = constant <i64: 10> : tile<i64>
                    %29 = addi %27, %28 : tile<i64>
                    %30 = constant <i64: 2> : tile<i64>
                    %31 = addi %26, %30 : tile<i64>
                    %32 = mini %29, %31 signed : tile<i64>
                    %33 = iota : tile<2xi64>
                    %34 = reshape %26 : tile<i64> -> tile<1xi64>
                    %35 = broadcast %34 : tile<1xi64> -> tile<2xi64>
                    %36 = addi %35, %33 : tile<2xi64>
                    %37 = constant <i64: 2> : tile<i64>
                    %38 = reshape %37 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<2xi64>
                    %40 = cmpi less_than %33, %39, signed : tile<2xi64> -> tile<2xi1>
                    %41 = reshape %32 : tile<i64> -> tile<1xi64>
                    %42 = broadcast %41 : tile<1xi64> -> tile<2xi64>
                    %43 = cmpi less_than %36, %42, signed : tile<2xi64> -> tile<2xi1>
                    %44 = andi %40, %43 : tile<2xi1>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = constant <i64: 4> : tile<i64>
                    %47 = addi %45, %46 : tile<i64>
                    %48 = cmpi less_than %23, %47, signed : tile<i64> -> tile<i1>
                    %49 = reshape %48 : tile<i1> -> tile<1xi1>
                    %50 = broadcast %49 : tile<1xi1> -> tile<2xi1>
                    %51 = andi %44, %50 : tile<2xi1>
                    %52 = reshape %23 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = exti %13 signed : tile<i32> -> tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1xi64>
                    %56 = broadcast %55 : tile<1xi64> -> tile<2xi64>
                    %57 = cmpi less_than %53, %56, unsigned : tile<2xi64> -> tile<2xi1>
                    %58 = constant <i64: 10> : tile<i64>
                    %59 = reshape %58 : tile<i64> -> tile<1xi64>
                    %60 = broadcast %59 : tile<1xi64> -> tile<2xi64>
                    %61 = muli %53, %60 : tile<2xi64>
                    %62 = exti %15 signed : tile<i32> -> tile<i64>
                    %63 = reshape %62 : tile<i64> -> tile<1xi64>
                    %64 = broadcast %63 : tile<1xi64> -> tile<2xi64>
                    %65 = cmpi less_than %36, %64, unsigned : tile<2xi64> -> tile<2xi1>
                    %66 = andi %57, %65 : tile<2xi1>
                    %67 = addi %61, %36 : tile<2xi64>
                    %68 = reshape %16 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %69 = broadcast %68 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %70 = offset %69, %67 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %71 = andi %66, %51 : tile<2xi1>
                    %72 = constant <f32: 0.0> : tile<f32>
                    %73 = reshape %72 : tile<f32> -> tile<1xf32>
                    %74 = broadcast %73 : tile<1xf32> -> tile<2xf32>
                    %75, %76 = load_ptr_tko weak %70, %71, %74 token=%8 : tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> \
                        tile<2xf32>, token
                    %77 = join_tokens %8, %76 : token
                    %78 = make_partition_view %20 : partition_view<tile=(2), tensor_view<?xf32, strides=[1]>>
                    %79 = constant <i64: 0> : tile<i64>
                    %80 = trunci %79 : tile<i64> -> tile<i32>
                    %81 = constant <i32: 2> : tile<i32>
                    %82 = divi %80, %81 unsigned : tile<i32>
                    %83 = store_view_tko weak %75, %78[%82] token = %77 : tile<2xf32>, partition_view<tile=(2), \
                        tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }
}
