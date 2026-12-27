//! Program-private storage, transformed global windows and cross-thread memory ordering.

use std::collections::{BTreeMap, HashMap, HashSet};

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArrayType, Atom, AtomId, ComparisonDirection, DataType, Dimension,
    DimensionOperation, EffectClass, Instruction, InstructionId, Memory, Operation as CoreOperation, ReferenceAccess,
    ReferenceAccessMode, ReferenceAccessOperation, ReferenceRegionInputBinding, ReferenceRoot, RegionId, RegionRef,
    Typed,
};
use ryft_kernels::{
    ASYNC_COPY_OPERATION_NAME, BlockMapping, GridExecution, KERNEL_CALL_OPERATION_NAME, KernelCallOperation,
    KernelOperation, KernelParameter, KernelParameterAccess, KernelSchedule, KernelSwapLowering,
    SCRATCH_OPERATION_NAME, TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, VerifiedKernel,
};
use ryft_mlir::dialects::triton::tt;
use ryft_mlir::dialects::{arith, scf};
use ryft_mlir::{Block, DetachedBlock, Size, Type, Value};

use crate::kernels::Error;

use super::{AxisFacts, Lowering, MemoryOrdering, Native, PromotedWindow, Promotion, Reference, append, shape};

impl<'c, 't> Lowering<'c, 't> {
    /// Proves that each allocation in the body can live entirely in a local SSA value. Charge the aligned logical
    /// allocations against the scratch budget even though no pointer escapes. The native compiler separately reports
    /// its shared memory use, which must also fit that budget.
    pub(super) fn validate_scratch(&self, kernel: &VerifiedKernel<'_>, schedule: &KernelSchedule) -> Result<(), Error> {
        let mut total = 0usize;
        let mut validate = |id: InstructionId| {
            let scratch = kernel.private_scratch(id).ok_or_else(|| Error::Unsupported {
                operation: SCRATCH_OPERATION_NAME,
                reason: "requires private, initialized whole windows in the entry region".into(),
            })?;

            if scratch.alignment() > 16 {
                return Err(Error::Unsupported {
                    operation: SCRATCH_OPERATION_NAME,
                    reason: "alignment exceeds 16 bytes".into(),
                });
            }

            if scratch.referent().data_type() != DataType::F32 {
                return Err(Error::Unsupported {
                    operation: SCRATCH_OPERATION_NAME,
                    reason: "requires unsharded dense row-major F32 device arrays".into(),
                });
            }

            let shape = device_shape(scratch.referent(), SCRATCH_OPERATION_NAME)?;
            self.physical(&shape)?;
            total = shape
                .iter()
                .try_fold(size_of::<f32>(), |bytes, extent| bytes.checked_mul(*extent))
                .and_then(|bytes| bytes.checked_next_multiple_of(scratch.alignment()))
                .and_then(|bytes| total.checked_add(bytes))
                .filter(|&bytes| schedule.maximum_scratch_bytes().is_none_or(|limit| limit != 0 && bytes <= limit))
                .ok_or_else(|| Error::Unsupported {
                    operation: SCRATCH_OPERATION_NAME,
                    reason: "aligned allocations exceed the scratch budget".into(),
                })?;

            Ok(())
        };

        for (id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
            if matches!(instruction.operation(), KernelOperation::Scratch(_)) {
                validate(id).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
            }
        }

        Ok(())
    }

    /// Computes the validity mask of a global window, intersecting root, enclosing window, and physical padding bounds,
    /// together with the global coordinate of each element along every allocation axis, paired with whether that
    /// coordinate lies inside its allocation axis. The mask is exactly the canonical window validity on the logical
    /// elements and false on the physical padding.
    pub(super) fn validity(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
    ) -> Result<(Vec<(Native<'c, 't>, Native<'c, 't>)>, Native<'c, 't>), Error> {
        let (indices, mut mask) = self.indices(block, &reference.shape)?;
        let valid = self.splat(block, reference.valid, DataType::Boolean, &reference.shape)?;

        mask = append(block, arith::andi(mask, valid, self.location)?)?;

        let zero = self.integer(block, 0)?;
        let zero = self.splat(block, zero, DataType::I64, &reference.shape)?;

        let mut coordinates = Vec::new();
        for axis in 0..reference.allocation.len() {
            let coordinate = if let Some(coordinate) = reference.fixed[axis] {
                self.splat(block, coordinate, DataType::I64, &reference.shape)?
            } else {
                let position = reference.axes.iter().position(|value| *value == axis).unwrap();
                let start = self.splat(block, reference.starts[position], DataType::I64, &reference.shape)?;
                let coordinate = append(block, arith::addi(start, indices[position], self.location)?)?;
                let limit = self.splat(block, reference.limits[position], DataType::I64, &reference.shape)?;
                let valid = append(
                    block,
                    arith::cmpi(coordinate, limit, arith::IntegerComparisonPredicate::SignedLessThan, self.location)?,
                )?;
                mask = append(block, arith::andi(mask, valid, self.location)?)?;
                coordinate
            };

            let limit = self.integer(block, reference.allocation[axis] as i64)?;
            let limit = self.splat(block, limit, DataType::I64, &reference.shape)?;
            let non_negative = append(
                block,
                arith::cmpi(
                    coordinate,
                    zero,
                    arith::IntegerComparisonPredicate::SignedGreaterThanOrEqual,
                    self.location,
                )?,
            )?;

            let below = append(
                block,
                arith::cmpi(coordinate, limit, arith::IntegerComparisonPredicate::SignedLessThan, self.location)?,
            )?;

            let inside = append(block, arith::andi(non_negative, below, self.location)?)?;
            mask = append(block, arith::andi(mask, inside, self.location)?)?;
            coordinates.push((coordinate, inside));
        }

        Ok((coordinates, mask))
    }

    /// Forms valid pointers and intersects the window's validity mask with the optional explicit `mask`.
    pub(super) fn pointers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        mask: Option<Native<'c, 't>>,
    ) -> Result<(Native<'c, 't>, Native<'c, 't>), Error> {
        if let Some(inside) = uniform_axes(reference) {
            return self.uniform_pointers(block, reference, &inside, mask);
        }

        let (coordinates, valid) = self.validity(block, reference)?;
        let zero = self.integer(block, 0)?;
        let zero = self.splat(block, zero, DataType::I64, &reference.shape)?;

        let mut offset = zero;
        let mut stride = 1usize;
        let bytes = ArrayAddressing::element_byte_width_for_data_type(reference.data_type);
        for (axis, (coordinate, inside)) in coordinates.into_iter().enumerate().rev() {
            let coordinate = append(block, arith::select(inside, coordinate, zero, self.location)?)?;
            let stride_value = self.integer(block, stride as i64)?;
            let stride_value = self.splat(block, stride_value, DataType::I64, &reference.shape)?;
            let contribution = append(block, arith::muli(coordinate, stride_value, self.location)?)?;
            offset = append(block, arith::addi(offset, contribution, self.location)?)?;
            stride = stride
                .checked_mul(reference.allocation[axis])
                .filter(|value| *value <= i64::MAX as usize / bytes)
                .ok_or_else(|| Error::Unsupported {
                    operation: "reference",
                    reason: "allocation strides exceed signed 64-bit byte offsets".into(),
                })?;
        }

        // Invalid elements use the root pointer. The memory operation must still exclude them with the mask.
        offset = append(block, arith::select(valid, offset, zero, self.location)?)?;

        let pointer = if reference.shape.is_empty() {
            reference.pointer
        } else {
            let r#type = self.context.tensor_type(
                reference.pointer.r#type()?,
                &self.physical(&reference.shape)?.into_iter().map(Size::Static).collect::<Vec<_>>(),
                None,
                self.location,
            )?;
            append(block, tt::splat(reference.pointer, r#type.as_ref(), self.location)?)?
        };

        let pointers = append(block, tt::addptr(pointer, offset, pointer.r#type()?, self.location)?)?;
        let mask = match mask {
            Some(mask) => append(block, arith::andi(valid, mask, self.location)?)?,
            None => valid,
        };

        Ok((pointers, mask))
    }

    /// Forms the pointers and the mask of a window that [`uniform_axes`] accepts. One scalar holds the validity of the
    /// whole window, and the offsets of its elements are the offset of its origin plus the index ranges of its axes.
    /// Triton derives the widths of vector loads, vector stores and asynchronous copies from pointers and masks of this
    /// form, and from none that select an offset or a validity for each element.
    fn uniform_pointers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        inside: &[bool],
        mask: Option<Native<'c, 't>>,
    ) -> Result<(Native<'c, 't>, Native<'c, 't>), Error> {
        let location = self.location;
        let zero = self.integer(block, 0)?;
        let bytes = ArrayAddressing::element_byte_width_for_data_type(reference.data_type);

        let mut valid = reference.valid;
        let mut origin = zero;
        let mut elements = None;
        let mut padding = None;
        let mut stride = 1usize;
        for axis in (0..reference.allocation.len()).rev() {
            let position = reference.axes.iter().position(|value| *value == axis);
            let (coordinate, checked) = match (reference.fixed[axis], position) {
                (Some(coordinate), _) => (coordinate, true),
                (None, Some(position)) => (reference.starts[position], !inside[position]),
                (None, None) => unreachable!(),
            };

            if checked {
                if let Some(position) = position.filter(|_| reference.fixed[axis].is_none()) {
                    let below = append(
                        block,
                        arith::cmpi(
                            coordinate,
                            reference.limits[position],
                            arith::IntegerComparisonPredicate::SignedLessThan,
                            location,
                        )?,
                    )?;
                    valid = append(block, arith::andi(valid, below, location)?)?;
                }

                let limit = self.integer(block, reference.allocation[axis] as i64)?;
                let non_negative = append(
                    block,
                    arith::cmpi(
                        coordinate,
                        zero,
                        arith::IntegerComparisonPredicate::SignedGreaterThanOrEqual,
                        location,
                    )?,
                )?;
                let below = append(
                    block,
                    arith::cmpi(coordinate, limit, arith::IntegerComparisonPredicate::SignedLessThan, location)?,
                )?;
                valid = append(block, arith::andi(valid, non_negative, location)?)?;
                valid = append(block, arith::andi(valid, below, location)?)?;
            }

            let stride_value = self.integer(block, stride as i64)?;
            let contribution = append(block, arith::muli(coordinate, stride_value, location)?)?;
            origin = append(block, arith::addi(origin, contribution, location)?)?;

            if let Some(position) = position.filter(|position| reference.shape[*position] > 1) {
                let indices = self.axis_indices(block, &reference.shape, position)?;
                let extent = reference.shape[position];
                if !extent.is_power_of_two() {
                    let limit = self.integer(block, extent as i64)?;
                    let limit = self.splat(block, limit, DataType::I64, &reference.shape)?;
                    let logical = append(
                        block,
                        arith::cmpi(indices, limit, arith::IntegerComparisonPredicate::SignedLessThan, location)?,
                    )?;
                    padding = Some(match padding {
                        Some(padding) => append(block, arith::andi(padding, logical, location)?)?,
                        None => logical,
                    });
                }

                let contribution = if stride == 1 {
                    indices
                } else {
                    let stride_value = self.splat(block, stride_value, DataType::I64, &reference.shape)?;
                    append(block, arith::muli(indices, stride_value, location)?)?
                };

                elements = Some(match elements {
                    Some(elements) => append(block, arith::addi(elements, contribution, location)?)?,
                    None => contribution,
                });
            }

            stride = stride
                .checked_mul(reference.allocation[axis])
                .filter(|value| *value <= i64::MAX as usize / bytes)
                .ok_or_else(|| Error::Unsupported {
                    operation: "reference",
                    reason: "allocation strides exceed signed 64-bit byte offsets".into(),
                })?;
        }

        // An invalid window addresses the root pointer, which no thread dereferences.
        let origin = append(block, arith::select(valid, origin, zero, location)?)?;
        let mut offset = self.splat(block, origin, DataType::I64, &reference.shape)?;
        if let Some(elements) = elements {
            offset = append(block, arith::addi(offset, elements, location)?)?;
        }

        let pointer = if reference.shape.is_empty() {
            reference.pointer
        } else {
            let r#type = self.context.tensor_type(
                reference.pointer.r#type()?,
                &self.physical(&reference.shape)?.into_iter().map(Size::Static).collect::<Vec<_>>(),
                None,
                location,
            )?;
            append(block, tt::splat(reference.pointer, r#type.as_ref(), location)?)?
        };

        let pointers = append(block, tt::addptr(pointer, offset, pointer.r#type()?, location)?)?;
        let mut valid = self.splat(block, valid, DataType::Boolean, &reference.shape)?;
        for mask in [padding, mask].into_iter().flatten() {
            valid = append(block, arith::andi(valid, mask, location)?)?;
        }

        Ok((pointers, valid))
    }

    /// Loads the valid elements of a clipped window selected by `mask`, taking `other` everywhere else.
    pub(super) fn read(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        mask: Option<Native<'c, 't>>,
        other: Native<'c, 't>,
    ) -> Result<Native<'c, 't>, Error> {
        let (pointer, mask) = self.pointers(block, reference, mask)?;
        append(
            block,
            tt::load(
                pointer,
                Some(mask),
                Some(other),
                None,
                false,
                self.r#type(reference.data_type, &reference.shape)?,
                self.location,
            )?,
        )
    }

    /// Reads the entire global window with zero padding, including when issuing a copy into private scratch.
    pub(super) fn read_whole(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
    ) -> Result<Native<'c, 't>, Error> {
        let zero = self.zero_or_one(block, reference.data_type, &reference.shape, false)?;
        self.read(block, reference, None, zero)
    }

    /// Writes only the valid elements of a global window that the optional Boolean tile `mask` selects.
    pub(super) fn write(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        value: Native<'c, 't>,
        mask: Option<Native<'c, 't>>,
    ) -> Result<(), Error> {
        let (pointer, mask) = self.pointers(block, reference, mask)?;
        block.append_operation(tt::store(pointer, value, Some(mask), None, false, self.location)?)?;
        Ok(())
    }

    /// Adds each valid element once. Only an exclusive reduction destination can relax the ordering of its additions.
    pub(super) fn atomic_add(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &KernelOperation,
        reference: &Reference<'c, 't>,
        value: Native<'c, 't>,
        mask: Option<Native<'c, 't>>,
    ) -> Result<(), Error> {
        let mode = match reference.data_type {
            DataType::F32 => tt::RmwOp::FloatAdd,
            DataType::I32 | DataType::I64 | DataType::U32 => tt::RmwOp::Add,
            _ => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "atomic additions require F32, I32, I64 or U32 elements".into(),
                });
            }
        };

        let (pointer, mask) = self.pointers(block, reference, mask)?;
        let semantics = atomic_semantics(operation);
        if self.cuda_capability.is_none()
            && reference.data_type == DataType::F32
            && semantics == tt::MemSemantic::AcquireRelease
        {
            // Even an initially full tile can have a partial mask after a failed comparison. Triton has no masked
            // compare-and-swap, and writing unchanged bits would still access an inactive element.
            if !reference.shape.is_empty() {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "strict `F32` atomic additions on ROCm require a scalar window because `tt.atomic_cas` \
                             cannot mask individual retries"
                        .into(),
                });
            }

            return self.atomic_add_f32(block, pointer, value, mask);
        }

        block.append_operation(tt::atomic_rmw(
            mode,
            pointer,
            value,
            Some(mask),
            semantics,
            tt::MemSyncScope::Gpu,
            value.r#type()?,
            self.location,
        )?)?;

        Ok(())
    }

    /// Adds one scalar on ROCm with a compare-and-swap, because a native global `F32` addition can flush subnormal
    /// operands and results to zero.
    fn atomic_add_f32(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: Native<'c, 't>,
        value: Native<'c, 't>,
        mask: Native<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let zero = self.zero_or_one(block, DataType::F32, &[], false)?;
        let types = [value.r#type()?, mask.r#type()?];
        let arguments = types.map(|element| (element, location));

        // Test the window validity and the explicit mask before touching storage. Only a failed comparison can reenter
        // the body.
        let mut before = self.context.block(&arguments);
        let expected = before.argument(0)?.as_ref();
        let active = before.argument(1)?.as_ref();
        before.append_operation(scf::condition(active, &[expected, active], location)?)?;

        let mut after = self.context.block(&arguments);
        let expected = after.argument(0)?.as_ref();
        let sum = append(&mut after, arith::addf(expected, value, location)?)?;
        let previous = append(
            &mut after,
            tt::atomic_cas(
                pointer,
                expected,
                sum,
                tt::MemSemantic::AcquireRelease,
                tt::MemSyncScope::Gpu,
                types[0],
                location,
            )?,
        )?;

        // Match the hardware comparison even for NaNs and signed zeros.
        let integer = self.context.signless_integer_type(32).as_ref();
        let left = append(&mut after, tt::bitcast(previous, integer, location)?)?;
        let right = append(&mut after, tt::bitcast(expected, integer, location)?)?;
        let failed =
            append(&mut after, arith::cmpi(left, right, arith::IntegerComparisonPredicate::NotEqual, location)?)?;
        after.append_operation(scf::r#yield(&[previous, failed], location)?)?;
        block.append_operation(scf::r#while(
            &[zero, mask],
            &types,
            before.try_into()?,
            after.try_into()?,
            location,
        )?)?;

        Ok(())
    }

    /// Prepares an additive update of `reference`, broadcasting a scalar to the window shape.
    pub(super) fn update(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &KernelOperation,
        reference: &Reference<'c, 't>,
        value: Native<'c, 't>,
        r#type: &ArrayIrType,
    ) -> Result<Native<'c, 't>, Error> {
        let ArrayIrType::Array(r#type) = r#type else {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "expected an ordinary array update".into(),
            });
        };

        if matches!(operation, KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)))
            && reference.data_type != DataType::F32
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "updates require the F32 element type of their reference".into(),
            });
        }

        if r#type.data_type() != reference.data_type {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "updates require the element type of their reference".into(),
            });
        }

        if r#type.rank() == 0 {
            return self.splat(block, value, reference.data_type, &reference.shape);
        }

        if shape(r#type)? != reference.shape {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "updates require the shape of their window or a scalar shape".into(),
            });
        }

        Ok(value)
    }

    /// Applies one supported reference transform while retaining physical coordinates and enclosing validity.
    pub(super) fn apply_transform(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &mut Reference<'c, 't>,
        transform: &ArrayReferenceTransform,
        binding: Option<(Native<'c, 't>, DataType)>,
        operation: &'static str,
    ) -> Result<(), Error> {
        self.charge(1)?;
        let location = self.location;
        match transform {
            ArrayReferenceTransform::Index { axis, index } => {
                let axis = *axis;
                let index = match index {
                    ArrayReferenceTransformIndex::Static(index) => self.integer(block, *index as i64)?,
                    ArrayReferenceTransformIndex::Dynamic => {
                        let (index, data_type) = binding.ok_or_else(|| Error::Unsupported {
                            operation,
                            reason: "dynamic reference transforms require a bound scalar".into(),
                        })?;

                        let extent = reference.shape[axis];
                        if extent == 0 {
                            return Err(Error::Unsupported {
                                operation,
                                reason: "cannot index an empty reference axis".into(),
                            });
                        }

                        // Resolve relative indices within the current view before applying its origin. Widen before
                        // adding the extent, and add it only for negative values so even `i64::MAX` cannot overflow.
                        let wide = self.context.signless_integer_type(64);
                        let index = match data_type {
                            DataType::I32 => append(block, arith::extsi(index, wide, location)?)?,
                            DataType::U32 => append(block, arith::extui(index, wide, location)?)?,
                            DataType::I64 => index,
                            _ => {
                                return Err(Error::Unsupported {
                                    operation,
                                    reason: "requires an I32, U32 or I64 reference index".into(),
                                });
                            }
                        };

                        let zero = self.integer(block, 0)?;
                        let extent_value = self.integer(block, extent as i64)?;
                        let negative = append(
                            block,
                            arith::cmpi(index, zero, arith::IntegerComparisonPredicate::SignedLessThan, location)?,
                        )?;
                        let shift = append(block, arith::select(negative, extent_value, zero, location)?)?;
                        let index = append(block, arith::addi(index, shift, location)?)?;
                        let index = append(block, arith::maxsi(index, zero, location)?)?;
                        let last = self.integer(block, (extent - 1) as i64)?;

                        append(block, arith::minsi(index, last, location)?)?
                    }
                };

                let coordinate = append(block, arith::addi(reference.starts[axis], index, location)?)?;
                let valid = append(
                    block,
                    arith::cmpi(
                        coordinate,
                        reference.limits[axis],
                        arith::IntegerComparisonPredicate::SignedLessThan,
                        location,
                    )?,
                )?;

                reference.valid = append(block, arith::andi(reference.valid, valid, location)?)?;

                // Keep the coordinate for address calculation after removing the axis from the view.
                reference.fixed[reference.axes.remove(axis)] = Some(coordinate);
                reference.starts.remove(axis);
                reference.limits.remove(axis);
                reference.facts.remove(axis);
                reference.shape.remove(axis);
            }
            ArrayReferenceTransform::Slice { axes } => {
                if axes.iter().any(|axis| axis.stride() != 1) {
                    return Err(Error::Unsupported {
                        operation,
                        reason: "strided reference transforms are unsupported".into(),
                    });
                }

                for (axis, selection) in axes.iter().enumerate() {
                    let offset = self.integer(block, selection.start() as i64)?;
                    let size = self.integer(block, selection.size() as i64)?;
                    let start = append(block, arith::addi(reference.starts[axis], offset, location)?)?;
                    let limit = append(block, arith::addi(start, size, location)?)?;

                    reference.starts[axis] = start;
                    reference.limits[axis] = append(block, arith::minsi(reference.limits[axis], limit, location)?)?;

                    // The type of a slice proves that it lies inside the view that it selects from.
                    let facts = &mut reference.facts[axis];
                    let offset = i64::try_from(selection.start()).ok();

                    facts.origin = facts.origin.zip(offset).and_then(|(origin, offset)| origin.checked_add(offset));
                    facts.multiple = greatest_common_divisor(facts.multiple, selection.start() as u64);

                    let bound =
                        facts.origin.and_then(|origin| origin.checked_add(i64::try_from(selection.size()).ok()?));

                    facts.bound = facts.bound.zip(bound).map(|(outer, inner)| outer.min(inner));
                    reference.shape[axis] = selection.size();
                }
            }
        }

        Ok(())
    }

    /// Starts the SSA values of the promoted windows whose scope begins at grid axis `axis` and returns their windows,
    /// which [`Self::grid`] stores when the scope ends. Every sequential axis from `axis` onward leaves these windows
    /// unchanged, so they are evaluated with the coordinates of those axes, which are not bound yet, set to zero. A
    /// read-write window starts from one load of its contents. A write-only window starts from zeros, which no read
    /// observes because the verifier proves that every read follows a definite write, and which equal the zeroed
    /// storage that the host interpreter gives write-only parameters.
    pub(super) fn open_windows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        call: &KernelCallOperation,
        pointers: &[Native<'c, 't>],
        coordinates: &[Native<'c, 't>],
        active: Native<'c, 't>,
        axis: usize,
    ) -> Result<Vec<Reference<'c, 't>>, Error> {
        let promoted = self
            .ordering
            .promotions
            .iter()
            .filter(|promotion| promotion.axis == axis)
            .map(|promotion| promotion.parameter)
            .collect::<Vec<_>>();
        if promoted.is_empty() {
            return Ok(Vec::new());
        }

        let mut coordinates = coordinates.to_vec();
        let zero = self.integer(block, 0)?;
        for (position, grid_axis) in call.grid().axes().iter().enumerate().skip(axis) {
            if grid_axis.execution() != GridExecution::Parallel {
                coordinates[position] = zero;
            }
        }

        let mut opened = Vec::with_capacity(promoted.len());
        for index in promoted {
            let parameter = &call.parameters()[index];
            let reference = self.window(block, call, parameter, pointers[index], &coordinates, active)?;
            let zero = self.zero_or_one(block, reference.data_type, &reference.shape, false)?;
            let value = match parameter.access() {
                KernelParameterAccess::ReadWrite => self.read(block, &reference, None, zero)?,
                _ => zero,
            };
            self.windows.push(PromotedWindow { pointer: reference.pointer, value });
            opened.push(reference);
        }

        Ok(opened)
    }

    /// Evaluates the window of `parameter` at the grid point `coordinates` as a global reference through `pointer`,
    /// which is valid only where `active` holds.
    pub(super) fn window(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        call: &KernelCallOperation,
        parameter: &KernelParameter,
        pointer: Native<'c, 't>,
        coordinates: &[Native<'c, 't>],
        active: Native<'c, 't>,
    ) -> Result<Reference<'c, 't>, Error> {
        let starts = self.mapping(block, parameter.mapping(), coordinates)?;
        let tile = parameter.mapping().block_shape().to_vec();
        let mut limits = Vec::new();
        for (start, extent) in starts.iter().zip(&tile) {
            let extent = self.integer(block, *extent as i64)?;
            limits.push(append(block, arith::addi(*start, extent, self.location)?)?);
        }

        let allocation = shape(&parameter.r#type())?;
        let complete = parameter.mapping().has_complete_tiles(call.grid(), &allocation);
        let facts = constant_starts(parameter.mapping())
            .into_iter()
            .enumerate()
            .map(|(axis, origin)| {
                let bound = origin.and_then(|origin| origin.checked_add(i64::try_from(tile[axis]).ok()?));
                let inside = origin
                    .zip(bound)
                    .is_some_and(|(origin, bound)| AxisFacts::contains(origin, tile[axis], bound, allocation[axis]));
                AxisFacts { inside: complete || inside, multiple: origin.map_or(1, i64::unsigned_abs), origin, bound }
            })
            .collect();

        Ok(Reference {
            data_type: parameter.r#type().data_type(),
            pointer,
            axes: (0..tile.len()).collect(),
            fixed: vec![None; allocation.len()],
            allocation,
            starts,
            limits,
            facts,
            shape: tile,
            valid: active,
        })
    }

    /// Returns the position in [`Self::windows`] of the promoted window that `reference` addresses, if any. Promoted
    /// windows are accessed only through their whole window, so their references are never transformed.
    pub(super) fn promoted(&self, reference: &Reference<'c, 't>) -> Option<usize> {
        self.windows.iter().position(|window| window.pointer == reference.pointer)
    }

    /// Restricts the Boolean tile `mask` to the valid elements of the global window `reference`.
    pub(super) fn intersect_mask(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        mask: Native<'c, 't>,
    ) -> Result<Native<'c, 't>, Error> {
        let (_, valid) = self.validity(block, reference)?;
        append(block, arith::andi(valid, mask, self.location)?)
    }
}

/// Returns the starts of the windows of `mapping` that are the same constant at every grid point.
fn constant_starts(mapping: &BlockMapping) -> Vec<Option<i64>> {
    let program = mapping.program();
    let mut values = program
        .atoms()
        .iter()
        .map(|atom| match atom {
            Atom::Constant(ArrayIrValue::Dimension(value)) => i64::try_from(value.extent()).ok(),
            _ => None,
        })
        .collect::<Vec<_>>();

    for instruction in program.instructions() {
        let ArrayIrOperation::Dimension(operation) = instruction.operation() else { continue };
        let inputs = instruction.inputs().iter().map(|id| values[id.index()]).collect::<Option<Vec<_>>>();
        values[instruction.outputs()[0].index()] = match (operation, inputs.as_deref()) {
            (DimensionOperation::Constant(operation), _) => i64::try_from(operation.value().extent()).ok(),
            (DimensionOperation::Add(_), Some([left, right])) => left.checked_add(*right),
            (DimensionOperation::Mul(_), Some([left, right])) => left.checked_mul(*right),
            _ => None,
        };
    }

    program.output_ids().iter().map(|id| values[id.index()]).collect()
}

/// Returns, for each surviving axis of `reference`, whether the window is known to lie inside its enclosing window and
/// its allocation along that axis, if one scalar can hold the validity of the whole window. That is the case when every
/// axis is known to lie inside, has a single element, or is cut into blocks of the extent of the window that the origin
/// of the window is aligned to. Returns `None` for every other window, including an empty one, whose elements need a
/// validity each.
fn uniform_axes(reference: &Reference<'_, '_>) -> Option<Vec<bool>> {
    reference
        .shape
        .iter()
        .zip(&reference.facts)
        .enumerate()
        .map(|(position, (extent, facts))| {
            let extent = u64::try_from(*extent).ok().filter(|extent| *extent > 0)?;
            let allocation = u64::try_from(reference.allocation[reference.axes[position]]).ok()?;
            let aligned = facts.multiple % extent == 0
                && allocation % extent == 0
                && facts.bound.is_some_and(|bound| u64::try_from(bound).is_ok_and(|bound| bound % extent == 0));
            (facts.inside || extent == 1 || aligned).then_some(facts.inside)
        })
        .collect()
}

/// Returns the greatest common divisor of two numbers, where zero is divisible by every number.
pub(super) fn greatest_common_divisor(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

/// Returns, for each atom of `region`, a number that divides its scalar value. Zero divides only a value of zero.
/// The `known` values are those of [`known_scalars`].
pub(super) fn known_multiples(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    known: &[Option<i64>],
) -> Vec<u64> {
    let mut values = known.iter().map(|value| value.map_or(1, i64::unsigned_abs)).collect::<Vec<_>>();
    for instruction in region.instructions() {
        let [output] = instruction.outputs() else { continue };
        if known[output.index()].is_some() {
            continue;
        }

        let inputs = instruction.inputs();
        let input = |position: usize| values[inputs[position].index()];
        values[output.index()] = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Mul(_))) => {
                input(0).checked_mul(input(1)).unwrap_or(1)
            }
            KernelOperation::Portable(ArrayIrOperation::Dimension(
                DimensionOperation::Add(_) | DimensionOperation::Min(_) | DimensionOperation::Max(_),
            )) => greatest_common_divisor(input(0), input(1)),
            _ => 1,
        };
    }

    values
}

/// Follows scalar constants through checked tile coordinates. Unknown inputs and unsuccessful bounds checks never
/// produce facts. In particular, a clipped reference index does not prove that an unrelated tile coordinate is valid.
pub(super) fn known_scalars(region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>) -> Vec<Option<i64>> {
    let mut values = region
        .atoms()
        .iter()
        .map(|atom| match atom {
            Atom::Constant(ArrayIrValue::Dimension(value)) => i64::try_from(value.extent()).ok(),
            Atom::Constant(ArrayIrValue::Array(value)) if value.r#type().rank() == 0 => {
                let bytes = value.logical_bytes();
                match value.r#type().data_type() {
                    DataType::I32 => Some(i64::from(i32::from_le_bytes(bytes.try_into().unwrap()))),
                    DataType::U32 => Some(i64::from(u32::from_le_bytes(bytes.try_into().unwrap()))),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    for instruction in region.instructions() {
        let [output] = instruction.outputs() else { continue };
        values[output.index()] = known_scalar(region, instruction, &values);
    }

    values
}

/// Propagates a scalar fact through one instruction. Returns `None` if the operation or its inputs leave the output
/// unknown, including when a conversion could fail its bounds check.
fn known_scalar(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    instruction: &Instruction<KernelOperation>,
    values: &[Option<i64>],
) -> Option<i64> {
    let KernelOperation::Portable(operation) = instruction.operation() else { return None };
    let inputs = instruction.inputs();
    match operation {
        ArrayIrOperation::Array(ArrayOperation::Compare(compare))
            if compare.direction() == ComparisonDirection::LessThan =>
        {
            Some(i64::from(values[inputs[0].index()]? < values[inputs[1].index()]?))
        }
        ArrayIrOperation::Array(ArrayOperation::Select(_)) => {
            let selected = if values[inputs[0].index()]? != 0 { inputs[1] } else { inputs[2] };
            values[selected.index()]
        }
        ArrayIrOperation::DimensionFromScalar(conversion) => {
            let r#type = region.atoms()[inputs[0].index()].r#type();
            let ArrayIrType::Array(r#type) = r#type.as_ref() else { return None };
            let value = values[inputs[0].index()]?;
            let range = conversion.input_extent_range(r#type.data_type())?;
            range.contains(&usize::try_from(value).ok()?).then_some(value)
        }
        ArrayIrOperation::Dimension(DimensionOperation::Mul(_)) => {
            values[inputs[0].index()]?.checked_mul(values[inputs[1].index()]?)
        }
        _ => None,
    }
}

/// The verifier separates writable program windows. Within one program, direct stores into a common view require no
/// cross-thread ordering if their intervals on at least one axis are disjoint. Use the entire logical tile, including
/// masked elements, so the proof is independent of the runtime row and the number of valid tail elements.
fn disjoint_tile_stores(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    accesses: &[(InstructionId, ReferenceAccess)],
    values: &[Option<i64>],
) -> bool {
    let mut stores = Vec::new();
    let mut view = None;
    for (id, _) in accesses {
        if id.region() != body.id() {
            return false;
        }

        let instruction = &body.instructions()[id.index()];
        let KernelOperation::TileStore(store) = instruction.operation() else { return false };
        let key = (store.transforms(), &instruction.inputs()[store.base_input_count()..]);
        if view.replace(key).is_some_and(|previous| previous != key) {
            return false;
        }

        stores.push((store.block_shape(), &instruction.inputs()[1..store.base_input_count() - 1]));
    }

    if stores.len() <= 1 {
        return true;
    }

    let mut intervals = Vec::with_capacity(stores.len());
    (0..stores[0].0.len()).any(|axis| {
        intervals.clear();
        for &(shape, starts) in &stores {
            let Some(start) = values[starts[axis].index()] else { return false };
            let Ok(extent) = i64::try_from(shape[axis]) else { return false };
            let Some(end) = start.checked_add(extent) else { return false };
            intervals.push((start, end));
        }

        intervals.sort_unstable();
        intervals.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    })
}

/// Returns whether a parameter's only access is a tile store in a loop of the entry region that writes a different
/// tile in every iteration, so that its stores need no ordering. The body must be a region of only that loop. The
/// proof needs one axis along which the start of the tile is the loop counter, which a checked conversion, a clamp to a
/// constant and a product with a constant can follow in that order. The counter must start at a known constant and
/// grow by a positive constant in each iteration, and the product must be at least the extent of the tile. A clamped
/// counter must select a tile outside of the destination, which stores nothing.
fn iteration_disjoint_tile_store(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    accesses: &[(InstructionId, ReferenceAccess)],
    bindings: &HashMap<ReferenceRoot, Vec<&ReferenceRegionInputBinding>>,
    values: &[Option<i64>],
) -> bool {
    let [(id, access)] = accesses else { return false };

    // Each loop that shares a body can supply a different destination, counter and bound. Only a single binding
    // directly from the entry loop lets us use that loop's constants to rule out wraparound.
    let Some([binding]) = bindings.get(&access.root()).map(Vec::as_slice) else { return false };
    if binding.instruction().region() != body.id() || binding.region_index() != 1 {
        return false;
    }

    let r#while = &body.instructions()[binding.instruction().index()];
    let KernelOperation::Portable(ArrayIrOperation::While(operation)) = r#while.operation() else { return false };
    let Some(bound) = operation.iteration_bound().and_then(|bound| i64::try_from(bound).ok()) else { return false };
    let Ok(region) = body.with_id(id.region()) else { return false };
    let instruction = &region.instructions()[id.index()];
    let KernelOperation::TileStore(store) = instruction.operation() else { return false };
    if store.is_atomic() || !store.transforms().is_empty() {
        return false;
    }

    let ArrayIrType::Reference(destination) = region.atoms()[instruction.inputs()[0].index()].r#type().into_owned()
    else {
        return false;
    };
    let Some(destination) = destination.referent().static_dimensions() else { return false };

    let local = known_scalars(region);
    let definition = |id: AtomId| region.instructions().iter().find(|instruction| instruction.outputs() == [id]);
    let constant_operand = |instruction: &Instruction<KernelOperation>| {
        let [left, right] = instruction.inputs() else { return None };
        match (local[left.index()], local[right.index()]) {
            (None, Some(constant)) => Some((*left, constant)),
            (Some(constant), None) => Some((*right, constant)),
            _ => None,
        }
    };

    let starts = &instruction.inputs()[1..store.base_input_count() - 1];
    starts.iter().zip(store.block_shape()).zip(&destination).any(|((start, extent), destination)| {
        let (Ok(extent), Ok(destination)) = (i64::try_from(*extent), i64::try_from(*destination)) else {
            return false;
        };

        let mut value = *start;
        let mut scale = 1i64;
        if let Some(instruction) = definition(value)
            && matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Mul(_)))
            )
        {
            let Some((operand, constant)) = constant_operand(instruction) else { return false };
            (value, scale) = (operand, constant);
        }

        let mut clamp = None;
        if let Some(instruction) = definition(value)
            && matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Min(_)))
            )
        {
            let Some((operand, constant)) = constant_operand(instruction) else { return false };
            (value, clamp) = (operand, Some(constant));
        }

        let mut range = 0..=i64::from(u32::MAX);
        if let Some(instruction) = definition(value)
            && let KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(conversion)) =
                instruction.operation()
        {
            let input = instruction.inputs()[0];
            let ArrayIrType::Array(r#type) = region.atoms()[input.index()].r#type().into_owned() else {
                return false;
            };
            let Some(admitted) = conversion.input_extent_range(r#type.data_type()) else { return false };
            let (Ok(first), Ok(last)) = (i64::try_from(*admitted.start()), i64::try_from(*admitted.end())) else {
                return false;
            };
            (value, range) = (input, first.max(*range.start())..=last.min(*range.end()));
        }

        // The counter is an input of the loop body, and the body returns the counter plus a constant in its place.
        let Some(position) = region.input_ids().iter().position(|input| *input == value) else { return false };
        let Some(step) = definition(region.output_ids()[position])
            .filter(|instruction| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_)))
                )
            })
            .and_then(constant_operand)
            .filter(|(operand, step)| *operand == value && *step >= 1)
            .map(|(_, step)| step)
        else {
            return false;
        };

        let Some(first) = values[r#while.inputs()[position].index()] else { return false };
        let Some(last) = bound
            .checked_sub(1)
            .and_then(|steps| steps.checked_mul(step))
            .and_then(|span| first.checked_add(span))
        else {
            return false;
        };

        range.contains(&first)
            && range.contains(&last)
            && scale >= extent
            && clamp.is_none_or(|clamp| clamp.checked_mul(scale).is_some_and(|start| start >= destination))
    })
}

/// Only a parameter used exclusively for tile reductions can relax the ordering of its atomic additions.
fn atomic_semantics(operation: &KernelOperation) -> tt::MemSemantic {
    if matches!(operation, KernelOperation::TileStore(store) if store.is_reduction()) {
        tt::MemSemantic::Relaxed
    } else {
        tt::MemSemantic::AcquireRelease
    }
}

/// Finds accesses that can follow another access in the set, or, walking backwards from the barriers,
/// the dimension conversions that can precede a barrier. Each branch inherits the same state. A second
/// traversal of a loop suffices to account for every subsequent iteration.
fn ordered_instructions(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    sources: &HashSet<InstructionId>,
    backwards: bool,
    mut seen: bool,
    visited: &mut HashMap<(RegionId, bool), bool>,
    ordered: &mut HashSet<InstructionId>,
) -> Result<bool, Error> {
    let key = (region.id(), seen);
    if let Some(&result) = visited.get(&key) {
        return Ok(result);
    }

    let instructions = region.instructions();
    for position in 0..instructions.len() {
        let index = if backwards { instructions.len() - 1 - position } else { position };
        let instruction = &instructions[index];
        let id = InstructionId::new(region.id(), index);
        let source = sources.contains(&id);
        let target = if backwards {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)))
        } else {
            source
        };

        if seen && target {
            ordered.insert(id);
        }

        seen |= source;

        let mut next = seen;

        for &child in instruction.regions() {
            next |= ordered_instructions(region.with_id(child)?, sources, backwards, seen, visited, ordered)?;
        }

        if next && !seen && matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
            for &child in instruction.regions() {
                ordered_instructions(region.with_id(child)?, sources, backwards, true, visited, ordered)?;
            }
        }

        seen = next;
    }

    visited.insert(key, seen);

    Ok(seen)
}

/// Selects the windows to promote to SSA values and the accesses that need workgroup barriers. Rejects the kernel when
/// neither mechanism can order dependent accesses across threads of one program.
pub(super) fn validate_memory_ordering(kernel: &VerifiedKernel<'_>) -> Result<MemoryOrdering, Error> {
    let call = kernel.definition().operation();
    let program = kernel.definition().body();
    let body = program.entry_region_ref();
    let references = kernel.definition().references();
    let analysis = references.analysis().analysis();

    // A zero extent leaves no active grid points. The launch either skips the loop body or masks every memory access,
    // so no window needs ordering or promotion.
    if call.grid().axes().iter().any(|axis| matches!(axis.extent(), Dimension::Static(0))) {
        return Ok(MemoryOrdering::default());
    }

    // Direct accesses by instruction, in program order within each region, together with the roots of the body that
    // they reach. Roots of nested region inputs resolve through the bindings of their attachments.
    let mut bindings = HashMap::<ReferenceRoot, Vec<&ReferenceRegionInputBinding>>::new();
    for binding in analysis.region_input_bindings() {
        // Bound inputs are reference-typed inputs of the attached region, which the analysis resolved.
        bindings.entry(analysis.root_of(binding.input()).unwrap()).or_default().push(binding);
    }

    let mut accesses = BTreeMap::<InstructionId, Vec<(ReferenceAccess, ReferenceRoot)>>::new();
    for access in analysis.access_modes() {
        let mut roots = vec![access.root()];
        while let Some(root) = roots.pop() {
            match bindings.get(&root) {
                Some(bound) => roots.extend(bound.iter().map(|binding| binding.root())),
                None => accesses.entry(access.instruction()).or_default().push((*access, root)),
            }
        }
    }

    // Every access comes from this verified body's reference analysis, including accesses in child regions.
    let conflict = |id, reason| {
        let instruction = program.instruction(id).unwrap();
        unordered(instruction.operation().name(), reason).at_instruction(id, instruction.provenance())
    };

    let mut ordering = MemoryOrdering::default();

    // Successive additions can use different threads, even across parameters. Only strict additions participate in the
    // program order.
    let mut additions = HashSet::new();
    for (&id, effects) in &accesses {
        if effects.iter().any(|(access, _)| access.mode() == ReferenceAccessMode::AtomicAccumulate)
            && atomic_semantics(program.instruction(id)?.operation()) != tt::MemSemantic::Relaxed
        {
            additions.insert(id);
        }
    }

    let repeats =
        call.grid().axes().iter().any(|axis| {
            axis.execution() == GridExecution::Sequential && !matches!(axis.extent(), Dimension::Static(1))
        });
    if !additions.is_empty() {
        ordered_instructions(body, &additions, false, repeats, &mut HashMap::new(), &mut ordering.barriers_before)?;
        ordering.ordered_atomics = !ordering.barriers_before.is_empty();
    }

    // Each whole read-write window has one load phase and one final store. Record where a barrier can
    // separate them if a value escapes an elementwise update of its own window.
    let mut read_write = HashMap::new();
    let mut scalar_values = None;

    for (index, (parameter, summary)) in call.parameters().iter().zip(references.parameters()).enumerate() {
        let Some(summary) = summary else { continue };

        // The verifier permits overlapping windows when the body never writes a parameter. Promoting a read-write
        // parameter in that case would introduce competing stores at scope exit.
        if !summary.is_mutated() {
            continue;
        }

        let root = summary.root();
        let modes = summary.modes();
        if modes.contains(&ReferenceAccessMode::AtomicAccumulate) {
            if modes.len() > 1 {
                return Err(unordered(KERNEL_CALL_OPERATION_NAME, "atomic and other accesses of one parameter"));
            }
            continue;
        }

        let read_write_parameter = parameter.access() == KernelParameterAccess::ReadWrite;
        let parameter_accesses = accesses
            .iter()
            .flat_map(|(instruction, accesses)| {
                accesses.iter().filter(|(_, accessed)| *accessed == root).map(|(access, _)| (*instruction, *access))
            })
            .collect::<Vec<_>>();

        // Partial windows cannot be promoted. The verifier separates programs, but consecutive accesses
        // within a program can assign the same element to different threads, including across loop iterations.
        let partial = parameter_accesses.iter().any(|(id, access)| {
            let whole = references.path(*id, access.input_index()).is_some_and(|path| path.is_root());
            let name = program.instruction(*id).unwrap().operation().name();
            !whole || [TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, ASYNC_COPY_OPERATION_NAME].contains(&name)
        });
        if partial {
            let values = scalar_values.get_or_insert_with(|| known_scalars(body));
            if !repeats
                && (disjoint_tile_stores(body, &parameter_accesses, values)
                    || iteration_disjoint_tile_store(body, &parameter_accesses, &bindings, values))
            {
                continue;
            }

            // A barrier between instructions cannot order the two halves of a live exchange or an add update.
            let mut direct = HashSet::new();
            for (id, access) in parameter_accesses {
                if matches!(program.instruction(id)?.operation(), KernelOperation::AsyncCopy(_)) {
                    return Err(conflict(id, "asynchronous copies of mutable windows"));
                }
                if !matches!(access.mode(), ReferenceAccessMode::Read | ReferenceAccessMode::Write)
                    && references.swap_lowering(id) != Some(KernelSwapLowering::Store)
                {
                    return Err(conflict(id, "exchanges and additive updates of partial windows"));
                }
                direct.insert(id);
            }

            ordered_instructions(body, &direct, false, repeats, &mut HashMap::new(), &mut ordering.barriers_before)?;
            continue;
        }

        // A separable tiling identifies the axes along which this window changes. A mixed-radix tiling uses every
        // varying grid coordinate, so no two steps can address the same window, even when several coordinates
        // contribute to a single block index.
        let tiling = parameter.mapping().tiling_axes();
        let mixed_radix = tiling.is_none() && parameter.mapping().has_mixed_radix_tiling(call.grid());
        let tiled_axes = tiling.as_deref().unwrap_or_default();

        // The first reason, if any, why accessing the window through memory would need ordering.
        let reason = if let Some((instruction, _)) = parameter_accesses
            .iter()
            .find(|(instruction, _)| references.swap_lowering(*instruction) == Some(KernelSwapLowering::Exchange))
        {
            Some(conflict(*instruction, "swaps whose old value is used"))
        } else if !read_write_parameter
            && modes
                .iter()
                .any(|mode| !matches!(mode, ReferenceAccessMode::Write | ReferenceAccessMode::ReadWrite))
        {
            Some(unordered(KERNEL_CALL_OPERATION_NAME, "reads after writes of one parameter"))
        } else if !read_write_parameter && parameter.mapping().block_shape().is_empty() {
            // Only the first thread of a program stores a scalar, in program order.
            continue;
        } else if call.grid().axes().iter().enumerate().any(|(index, axis)| {
            axis.execution() != GridExecution::Parallel
                && !matches!(axis.extent(), Dimension::Static(1))
                && !mixed_radix
                && !tiled_axes.contains(&Some(index))
        }) {
            if tiling.is_none() {
                return Err(Error::Unsupported {
                    operation: KERNEL_CALL_OPERATION_NAME,
                    reason: "cannot prove a separable or mixed-radix tiling for sequential writes".into(),
                });
            }
            Some(unordered(KERNEL_CALL_OPERATION_NAME, "windows that repeat along a sequential grid axis"))
        } else if let Some(instruction) = body.instructions().iter().enumerate().find_map(|(index, instruction)| {
            (!instruction.regions().is_empty()
                && analysis
                    .transitive_access(InstructionId::new(body.id(), index))
                    .is_some_and(|access| access.roots().any(|accessed| accessed == root)))
            .then_some(InstructionId::new(body.id(), index))
        }) {
            Some(conflict(instruction, "accesses of a mutable window inside control flow"))
        } else {
            let mut written = false;
            let mut reason = None;
            for (instruction, access) in &parameter_accesses {
                match access.mode() {
                    ReferenceAccessMode::Read | ReferenceAccessMode::Accumulate if written => {
                        reason = Some(conflict(*instruction, "reads after writes of one parameter"));
                    }
                    ReferenceAccessMode::Read => continue,
                    _ if written => reason = Some(conflict(*instruction, "repeated writes of one window")),
                    _ => {
                        written = true;
                        continue;
                    }
                }
                break;
            }
            reason
        };

        let before = match reason {
            // All reads precede the single direct write in the entry region.
            None => parameter_accesses.last().unwrap().0,
            Some(reason) if tiling.is_none() && !mixed_radix => return Err(reason),
            Some(reason) => {
                // One SSA value can hold the window across all sequential axes after the last one that tiles it. If an
                // outer axis repeats the window and an inner axis tiles it, the window changes within the outer loop
                // and promotion cannot resolve the ordering conflict.
                let mut axis = 0;
                let mut repeats = false;
                for (position, grid_axis) in call.grid().axes().iter().enumerate() {
                    if grid_axis.execution() == GridExecution::Parallel
                        || matches!(grid_axis.extent(), Dimension::Static(1))
                    {
                        continue;
                    }
                    if !mixed_radix && !tiled_axes.contains(&Some(position)) {
                        repeats = true;
                    } else if repeats {
                        return Err(reason);
                    } else {
                        axis = position + 1;
                    }
                }
                ordering.promotions.push(Promotion { parameter: index, axis });

                // All promoted loads precede the body and every active scope executes it at least once.
                InstructionId::new(body.id(), 0)
            }
        };

        if read_write_parameter {
            read_write.insert(root, before);
        }
    }

    if !read_write.is_empty() {
        order_read_write_values(body, &accesses, &read_write, &mut ordering.barriers_before)?;
    }

    if !ordering.barriers_before.is_empty() && program.effects().classes().contains(EffectClass::OrderedAssertion) {
        ordered_instructions(
            body,
            &ordering.barriers_before,
            true,
            repeats,
            &mut HashMap::new(),
            &mut ordering.checks_before_barriers,
        )?;
    }

    Ok(ordering)
}

/// Tracks values that depend elementwise on a single read-write window. Its own write already depends on the
/// corresponding load. If a value escapes to another window, a different layout or a region boundary, all threads
/// must finish their loads before any thread can overwrite the window.
fn order_read_write_values(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    accesses: &BTreeMap<InstructionId, Vec<(ReferenceAccess, ReferenceRoot)>>,
    read_write: &HashMap<ReferenceRoot, InstructionId>,
    barriers_before: &mut HashSet<InstructionId>,
) -> Result<(), Error> {
    let mut read = HashMap::<AtomId, ReferenceRoot>::new();
    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        let mut target = None;
        for (access, root) in accesses.get(&id).into_iter().flatten() {
            if !read_write.contains_key(root) {
                continue;
            }
            if matches!(access.mode(), ReferenceAccessMode::Read | ReferenceAccessMode::ReadWrite) {
                read.extend(instruction.outputs().iter().map(|output| (*output, *root)));
            }
            if access.mode() != ReferenceAccessMode::Read {
                target = Some(*root);
            }
        }

        for &child in instruction.regions() {
            order_read_write_values(region.with_id(child)?, accesses, read_write, barriers_before)?;
        }

        let mut sources = instruction.inputs().iter().filter_map(|input| read.get(input).copied());
        let Some(root) = sources.next() else { continue };
        if sources.clone().any(|other| other != root) {
            barriers_before.insert(read_write[&root]);
            barriers_before.extend(sources.map(|source| read_write[&source]));
            continue;
        }

        if matches!(
            instruction.operation(),
            KernelOperation::Portable(
                ArrayIrOperation::Compare(_)
                    | ArrayIrOperation::Array(
                        ArrayOperation::Add(_)
                            | ArrayOperation::Sub(_)
                            | ArrayOperation::Mul(_)
                            | ArrayOperation::Neg(_)
                            | ArrayOperation::Compare(_)
                            | ArrayOperation::Select(_)
                    ),
            ),
        ) {
            read.extend(instruction.outputs().iter().map(|output| (*output, root)));
        } else if target != Some(root) {
            barriers_before.insert(read_write[&root]);
        }
    }

    for output in region.output_ids() {
        if let Some(root) = read.get(output) {
            barriers_before.insert(read_write[root]);
        }
    }

    Ok(())
}

/// Checks the common device storage contract for global parameters and private scratch windows.
pub(super) fn device_shape(r#type: &ArrayType, operation: &'static str) -> Result<Vec<usize>, Error> {
    if !matches!(
        r#type.data_type(),
        DataType::F16 | DataType::BF16 | DataType::F32 | DataType::I32 | DataType::I64 | DataType::U32,
    ) || r#type.memory() != Memory::Device
        || r#type.sharding().is_some()
        || !r#type.has_contiguous_row_major_layout()
    {
        return Err(Error::Unsupported {
            operation,
            reason: "requires unsharded dense row-major F16, BF16, F32, I32, I64 or U32 device arrays".into(),
        });
    }
    shape(r#type)
}

/// Rejects `accesses` whose correctness depends on ordering between the threads of one program.
fn unordered(operation: &'static str, accesses: &str) -> Error {
    Error::Unsupported {
        operation,
        reason: format!("{accesses} need a CTA barrier outside the supported access pattern"),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, ArrayElement, ArraySliceAxis, DimensionBounds, DimensionFromScalarOperation, DimensionType,
        IotaOperation, Placeholder, ProgramBuilder, REFERENCE_READ_OPERATION_NAME, ReferenceRead, ReferenceWrite,
        WhileOperation,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelDefinition, KernelInitializationError, MappingExpression,
        ParameterWindow, TileStoreOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, DialectHandle, Operation, WalkOrder, WalkResult};

    use crate::kernels::Options;

    use super::super::tests::{lower, lowered_module, lowering, rejection};
    use super::*;

    /// Replaces six columns of one row, leaving the other rows unchanged.
    #[kernel(crate = "ryft_kernels")]
    fn update_cache<T: ArrayElement>(
        #[input(data_type = T, rank = 0)] row: &Array,
        #[input(data_type = T, rank = 1)] values: &Array,
        #[inout(data_type = T, rank = 2)] cache: &mut Array,
    ) {
        let destination = cache.dynamic_index(0, row.load()).tiles([4]);
        let source = values.tiles([4]).pad(0);
        destination.store([0i32], source.load([0i32]));
        destination.store([1i32], source.load([1i32]));
    }

    /// Copies a flat array in rounds of 128 workers, including any partial block and idle workers in the last round.
    #[kernel(
        crate = "ryft_kernels",
        grid(worker = 128, step = sequential(input.shape()[0].div_ceil(32).div_ceil(128))),
    )]
    fn copy_flat(
        #[input(data_type = U32, rank = 1, block = [32], index = [worker + 128 * step], boundary = masked)]
        input: &Array,
        #[output(
            data_type = U32,
            shape = [input.shape()[0]],
            block = [32],
            index = [worker + 128 * step],
            boundary = masked,
        )]
        output: &mut Array,
    ) {
        output.store(input.load_or(0u32));
    }

    /// Doubles the same read-write window twice at each grid point. The second read needs the first write, so lowering
    /// must either promote the window or reject the mapping.
    fn flat_updates(axes: Vec<GridAxis>, stride: usize) -> KernelDefinition {
        let worker = MappingExpression::GridCoordinate(0);
        let step = MappingExpression::GridCoordinate(1);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![worker + MappingExpression::Constant(stride) * step],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(axes).unwrap(),
            vec![(ArrayType::new_static(DataType::F32, [10]), KernelParameterAccess::ReadWrite, window)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[0].write(&value.add(&value)?)?;
            let value = references[0].read()?;
            references[0].write(&value.add(&value)?)
        })
        .unwrap()
    }

    /// Returns the launch grid and the memory accesses in loop order. The number of inputs distinguishes masked
    /// accesses from unmasked accesses and loops with carried values from those without.
    fn loop_accesses(kernel: &VerifiedKernel<'_>) -> ([u32; 3], Vec<String>) {
        let context = Context::new();
        let lowered = lower(&context, kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        let mut operations = Vec::new();
        lowered.module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if matches!(name, "scf.for" | "tt.load" | "tt.store" | "scf.yield") {
                operations.push(format!("{name}({})", operation.operand_count()));
            }
            WalkResult::Advance
        });
        (lowered.grid, operations)
    }

    #[test]
    fn test_lowering_apply_transform() {
        let context = Context::new();
        context.load_dialect(DialectHandle::arith().unwrap()).unwrap();
        let mut lowering = lowering(&context);
        let pointer = context.triton_tt_pointer_type(context.float32_type(), 1).unwrap();
        let mut block = context.block(&[(pointer, context.unknown_location())]);
        let original = Reference {
            data_type: DataType::F32,
            pointer: block.argument(0).unwrap().as_ref(),
            allocation: vec![4],
            axes: vec![0],
            fixed: vec![None],
            starts: vec![lowering.integer(&mut block, 0).unwrap()],
            limits: vec![lowering.integer(&mut block, 4).unwrap()],
            facts: vec![AxisFacts { inside: false, multiple: 1, origin: None, bound: None }],
            shape: vec![4],
            valid: lowering.boolean(&mut block, true).unwrap(),
        };

        let mut reference = original.clone();
        lowering
            .apply_transform(
                &mut block,
                &mut reference,
                &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
                None,
                REFERENCE_READ_OPERATION_NAME,
            )
            .unwrap();
        assert_eq!(reference.shape, [2]);

        lowering
            .apply_transform(
                &mut block,
                &mut reference,
                &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
                None,
                REFERENCE_READ_OPERATION_NAME,
            )
            .unwrap();
        assert_eq!(
            (reference.axes.len(), reference.starts.len(), reference.limits.len(), reference.shape.len()),
            (0, 0, 0, 0)
        );
        assert!(reference.fixed[0].is_some());

        for (transform, expected) in [
            (
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                "dynamic reference transforms require a bound scalar",
            ),
            (
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 2)] },
                "strided reference transforms are unsupported",
            ),
        ] {
            let result = lowering.apply_transform(
                &mut block,
                &mut original.clone(),
                &transform,
                None,
                REFERENCE_READ_OPERATION_NAME,
            );
            assert!(matches!(
                result,
                Err(Error::Unsupported { operation: REFERENCE_READ_OPERATION_NAME, reason }) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_validate_memory_ordering_unmodified_read_write_parameters() {
        // Both programs share the two scalars. The body reads only the first and never writes either one.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)]).unwrap(),
            vec![(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray); 2],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let _ = references[0].read()?;
            Ok(())
        })
        .unwrap();

        let verified = definition.verify().unwrap();
        let (grid, accesses) = loop_accesses(&verified);
        assert_eq!(grid, [2, 1, 1]);
        assert_eq!(accesses, ["scf.for(3)", "tt.load(3)", "scf.yield(0)"]);
    }

    #[test]
    fn test_validate_memory_ordering_flat_workers() {
        // 10,001 logical blocks exceed the enumeration budget. Only the first element of block 10,000 is active,
        // and the remaining workers in the final round have no elements to access.
        let definition = copy_flat::definition(&ArrayType::new_static(DataType::U32, [320_001])).unwrap();
        let verified = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&verified).unwrap();
        assert!(ordering.promotions.is_empty());
        assert!(ordering.barriers_before.is_empty());

        // The loop has only its three bounds and both accesses retain their masks.
        let (grid, accesses) = loop_accesses(&verified);
        assert_eq!(grid, [128, 1, 1]);
        assert_eq!(accesses, ["scf.for(3)", "tt.load(3)", "tt.store(3)", "scf.yield(0)"]);

        // A proof of disjointness does not relax Triton's signed indexing limit.
        let oversized = copy_flat::definition(&ArrayType::new_static(DataType::U32, [i32::MAX as usize + 1])).unwrap();
        assert_eq!(rejection(&oversized), ("array", "array extents exceed signed 32-bit indexing".to_owned()));
    }

    #[test]
    fn test_validate_memory_ordering_promotes_each_flat_step() {
        let definition = flat_updates(vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)], 2);
        let verified = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&verified).unwrap();
        assert_eq!(ordering.promotions, [Promotion { parameter: 0, axis: 2 }]);
        assert!(ordering.barriers_before.is_empty());

        // Each step loads and stores only once. The two final elements are outside the four assigned blocks.
        let input = Array::vector(vec![1.0f32; 10]).unwrap();
        let expected = Array::vector(vec![4.0f32, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 1.0, 1.0]).unwrap();
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));

        let (grid, accesses) = loop_accesses(&verified);
        assert_eq!(grid, [2, 1, 1]);
        assert_eq!(accesses, ["scf.for(3)", "tt.load(3)", "tt.store(3)", "scf.yield(0)"]);

        // An empty grid launches one inactive program and must never store a promoted value at loop exit.
        let empty = flat_updates(vec![GridAxis::parallel(2usize), GridAxis::sequential(0usize)], 2);
        let verified = empty.verify().unwrap();
        assert!(validate_memory_ordering(&verified).unwrap().promotions.is_empty());
        assert_eq!(loop_accesses(&verified).0, [1, 1, 1]);
        let input = Array::vector(vec![1.0f32; 10]).unwrap();
        assert_eq!(empty.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_validate_memory_ordering_rejects_unproven_flat_steps() {
        // Coordinates (1, 0) and (0, 1) are incomparable even when both axes are sequential.
        let colliding = flat_updates(vec![GridAxis::sequential(2usize), GridAxis::sequential(2usize)], 1);
        assert_eq!(colliding.verify().err(), Some(KernelInitializationError::OverlappingWindows { parameter: 0 }));

        // Portable execution can enumerate these small read-write mappings. Neither a hole in the strides nor an
        // unaccounted repetition qualifies for promotion through the mixed-radix proof.
        let gapped = flat_updates(vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)], 3);
        let repeated = flat_updates(
            vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize), GridAxis::sequential(2usize)],
            2,
        );
        for definition in [&gapped, &repeated] {
            assert_eq!(
                rejection(definition),
                ("kernel_call", "cannot prove a separable or mixed-radix tiling for sequential writes".to_owned()),
            );
        }
    }

    #[test]
    fn test_lower_dynamic_row_stores() {
        /// Checks the interpreted and the lowered kernel for one element type, whose row index can be any value.
        fn check<T: ArrayElement + From<i32>>(minimum: T, maximum: T, tile: &str) {
            let elements = |values: &[i32]| values.iter().map(|&value| T::from(value)).collect::<Vec<_>>();
            let row = Array::scalar(minimum).unwrap().r#type().into_owned();
            let values = Array::vector(elements(&[-10, -11, -12, -13, -14, -15])).unwrap();
            let original = (0..18).collect::<Vec<i32>>();
            let cache = Array::matrix(3, 6, elements(&original)).unwrap();
            let definition = update_cache::definition::<T>(&row, &values.r#type(), &cache.r#type()).unwrap();

            for (index, target) in [
                (T::from(1), 1),
                (T::from(-1), 2),
                (T::from(-3), 0),
                (T::from(-100), 0),
                (T::from(100), 2),
                (minimum, 0),
                (maximum, 2),
            ] {
                let index = Array::scalar(index).unwrap();
                let mut expected = original.clone();
                expected[6 * target..6 * (target + 1)].copy_from_slice(&[-10, -11, -12, -13, -14, -15]);
                assert_eq!(
                    definition.interpret(vec![index, values.clone(), cache.clone()], 1),
                    Ok(vec![Array::matrix(3, 6, elements(&expected)).unwrap()]),
                );
            }

            let batched = definition.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
            for definition in [&definition, &batched] {
                let module = lowered_module(definition);
                assert_eq!(module.matches("tt.load").count(), 3);
                assert_eq!(module.matches("tt.store").count(), 2);
                assert!(!module.contains("ttg.barrier"));
                assert_eq!(module.matches("arith.maxsi").count(), 1);
                assert!(module.contains("arith.extsi"));
                assert!(module.contains("arith.minsi"));
                assert!(module.contains(tile));
                assert!(!module.contains("tt.assert"));
            }
        }

        check(i32::MIN, i32::MAX, "tensor<4x!tt.ptr<i32>>");
        check(i64::MIN, i64::MAX, "tensor<4x!tt.ptr<i64>>");
    }

    #[test]
    fn test_lower_tile_store_ordering() {
        /// Reuses a destination tile while changing the value to be stored.
        #[kernel(crate = "ryft_kernels")]
        fn overwrite(
            #[input(data_type = I32, rank = 0)] row: &Array,
            #[input(data_type = I32, rank = 1)] values: &Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([0i32], source.load([1i32]));
        }

        /// The selected row permits negative indices, but its checked tile coordinate must still be non-negative.
        #[kernel(crate = "ryft_kernels")]
        fn checked(
            #[input(data_type = I32, rank = 0)] row: &Array,
            #[input(data_type = I32, rank = 1)] values: &Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut Array,
        ) {
            let index = row.load();
            let destination = cache.dynamic_index(0, index).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([index], source.load([0i32]));
        }

        let row = ArrayType::new_static(DataType::I32, []);
        let values = ArrayType::new_static(DataType::I32, [6]);
        let cache = ArrayType::new_static(DataType::I32, [3, 6]);

        let overlapping = overwrite::definition(&row, &values, &cache).unwrap();
        let ordering = validate_memory_ordering(&overlapping.verify().unwrap()).unwrap();
        assert_eq!(ordering.barriers_before.len(), 1);
        let body = overlapping.body().entry_region_ref();
        let last = body
            .instructions()
            .iter()
            .rposition(|instruction| matches!(instruction.operation(), KernelOperation::TileStore(_)))
            .unwrap();
        assert!(ordering.barriers_before.contains(&InstructionId::new(body.id(), last)));

        let checked = checked::definition(&row, &values, &cache).unwrap();
        assert_eq!(lowered_module(&checked).matches("tt.assert").count(), 1);
        let empty = checked.batched(0, &[None, None, Some(0)], 10).unwrap();
        assert!(!lowered_module(&empty).contains("tt.assert"));
    }

    #[test]
    fn test_validate_memory_ordering_loop_tile_stores() {
        /// Stores one row in each iteration, at the position of the loop counter.
        #[kernel(crate = "ryft_kernels")]
        fn advancing(
            #[input(data_type = U32, rank = 0)] counts: &Array,
            #[inout(data_type = F32, rank = 2)] values: &mut Array,
        ) {
            let rows = values.tiles([1, 4]);
            let count = counts.load().reshape([]);
            let mut visit = 0u32;
            #[bound(3)]
            while visit < count {
                rows.store([visit, 0u32], full::<f32>([1, 4], 1.0));
                visit += 1u32;
            }
        }

        /// Stores the same row in each iteration.
        #[kernel(crate = "ryft_kernels")]
        fn repeating(
            #[input(data_type = U32, rank = 0)] counts: &Array,
            #[inout(data_type = F32, rank = 2)] values: &mut Array,
        ) {
            let rows = values.tiles([1, 4]);
            let count = counts.load().reshape([]);
            let mut visit = 0u32;
            #[bound(3)]
            while visit < count {
                rows.store([0u32, 0u32], full::<f32>([1, 4], 1.0));
                visit += 1u32;
            }
        }

        /// Repeats a loop that stores one row in each iteration.
        #[kernel(crate = "ryft_kernels")]
        fn nested(
            #[input(data_type = U32, rank = 0)] counts: &Array,
            #[inout(data_type = F32, rank = 2)] values: &mut Array,
        ) {
            let rows = values.tiles([1, 4]);
            let count = counts.load().reshape([]);
            let mut pass = 0u32;
            #[bound(2)]
            while pass < 2u32 {
                let mut visit = 0u32;
                #[bound(3)]
                while visit < count {
                    rows.store([visit, 0u32], full::<f32>([1, 4], 1.0));
                    visit += 1u32;
                }
                pass += 1u32;
            }
        }

        let count = ArrayType::new_static(DataType::U32, []);
        let values = ArrayType::new_static(DataType::F32, [3, 4]);

        // No two iterations store the same row, so the stores need no barrier and Triton can pipeline the loop.
        let advancing = advancing::definition(&count, &values).unwrap();
        assert!(validate_memory_ordering(&advancing.verify().unwrap()).unwrap().barriers_before.is_empty());

        let repeating = repeating::definition(&count, &values).unwrap();
        assert_eq!(validate_memory_ordering(&repeating.verify().unwrap()).unwrap().barriers_before.len(), 1);

        // The second pass stores the same rows again, although no two iterations of a single pass do.
        let nested = nested::definition(&count, &values).unwrap();
        assert_eq!(validate_memory_ordering(&nested.verify().unwrap()).unwrap().barriers_before.len(), 1);
    }

    #[test]
    fn test_validate_memory_ordering_shared_loop_tile_store() {
        let destination = Array::matrix(1, 6, vec![0u32; 6]).unwrap();
        let parameter =
            KernelParameter::whole_array(destination.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter; 2]).unwrap();
        let reference = call.parameters()[0].body_type();
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::U32));

        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        condition.add_input(reference.clone());
        condition.add_input(scalar.clone());
        condition.add_input(scalar.clone());
        let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, ArrayIrValue<Array>>(vec![predicate], vec![Placeholder; 3], Placeholder)
            .unwrap();

        // The row counter wraps after two increments. The column advances by one element, so the third store assigns
        // columns 2 and 3 to different threads than the first store.
        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let target = body.add_input(reference);
        let row = body.add_input(scalar.clone());
        let column = body.add_input(scalar);
        let bounds = DimensionBounds::non_negative(Some(1usize << 32)).unwrap();
        let mut inputs = vec![target];
        for (name, input) in [("row", row), ("column", column)] {
            let conversion = DimensionFromScalarOperation::new(DimensionType::new(name, bounds));
            inputs.push(body.add_instruction(conversion, vec![], vec![input], None).unwrap()[0]);
        }

        let values = ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::U32, [1, 4]), 1).unwrap());
        inputs.push(body.add_instruction(values, vec![], vec![], None).unwrap()[0]);
        let store = TileStoreOperation::new(vec![1, 4], BoundaryPolicy::Masked).unwrap();
        body.add_instruction(store, vec![], inputs, None).unwrap();

        let step = body.add_constant(ArrayIrValue::Array(Array::scalar(1u32 << 31).unwrap()));
        let one = body.add_constant(ArrayIrValue::Array(Array::scalar(1u32).unwrap()));
        let row = body.add_instruction(AddOperation::new(), vec![], vec![row, step], None).unwrap()[0];
        let column = body.add_instruction(AddOperation::new(), vec![], vec![column, one], None).unwrap()[0];
        let body = body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![target, row, column],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        // Only the first loop has a bound small enough to rule out wraparound.
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let condition = entry.import_program(condition);
        let body = entry.import_program(body);
        let zero = entry.add_constant(ArrayIrValue::Array(Array::scalar(0u32).unwrap()));
        for (parameter, bound) in call.parameters().iter().zip([2, 3]) {
            let reference = entry.add_input(parameter.body_type());
            let operation = WhileOperation::new().with_iteration_bound(bound).unwrap();
            entry.add_instruction(operation, vec![condition, body], vec![reference, zero, zero], None).unwrap();
        }

        let definition =
            KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        let kernel = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&kernel).unwrap();
        assert_eq!(ordering.barriers_before, HashSet::from([InstructionId::new(body, 3)]));
        if DialectHandle::triton_ttg().is_ok() {
            assert_eq!(lowered_module(&definition).matches("ttg.barrier").count(), 2);
        }

        assert_eq!(
            definition.interpret(vec![destination.clone(), destination], 1),
            Ok(vec![
                Array::matrix(1, 6, vec![0u32, 1, 2, 3, 0, 0]).unwrap(),
                Array::matrix(1, 6, vec![0u32, 1, 0, 1, 2, 3]).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_device_shape() {
        for data_type in [DataType::F16, DataType::BF16, DataType::F32, DataType::I32, DataType::I64, DataType::U32] {
            assert_eq!(device_shape(&ArrayType::new_static(data_type, [2, 3]), "parameter").unwrap(), [2, 3]);
        }

        // The lowering has no unsigned 64-bit arithmetic, so it must not treat `U64` elements as signed.
        for r#type in [
            ArrayType::new_static(DataType::U64, [2, 3]),
            ArrayType::new_static(DataType::F64, [2, 3]),
            ArrayType::new_static(DataType::I64, [2, 3]).with_memory(Memory::Host { pinned: false }),
        ] {
            assert!(matches!(
                device_shape(&r#type, "parameter"),
                Err(Error::Unsupported { operation: "parameter", reason })
                    if reason == "requires unsharded dense row-major F16, BF16, F32, I32, I64 or U32 device arrays",
            ));
        }
    }
}
