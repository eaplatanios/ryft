//! Kernel bodies as programs over values, from which [`differentiation`](crate::differentiation) derives new kernels.
//!
//! A kernel body reads and writes its arrays through references, may load tiles of whole arrays and may mask the
//! elements of a window. The differentiation rules of array IR know nothing about tiles and masks. A
//! [`NormalizedKernel`] therefore separates the memory accesses of one grid point from its computation. Refer to
//! [`differentiation`](crate::differentiation#bodies-as-programs-over-values) for the reasons and the semantics.
//!
//!   1. Tile loads in the entry region from a differentiated input become reads of smaller windows, each of which gets
//!      its own parameter.
//!   2. Masked loads and stores become reads, writes and selections.
//!   3. Loads that only a kernel supports and that are constant for the derivative move to a separate program, whose
//!      results the body takes as additional inputs.
//!   4. A loop that still loads tiles takes padded arrays and slices them at the original element starts. A full tile
//!      of padding on each high edge makes a slice whose start is clamped to that edge read only padding. The derived
//!      kernel reads each tile in its loop, so the padded arrays exist only in the program over values.
//!
//! For example, consider a kernel that multiplies tiles of `x` and `w`, where `w` is not differentiated. The program at
//! the end is what the differentiation rules see. It returns the contents of `y` instead of storing them.
//!
//! ```text
//!     y.store(x_tiles.load([i]) * w_tiles.load([i + 1]))      x and w: whole arrays
//!                             │
//!                             ▼
//!     window of x: x[2i..2i+2]
//!     loads:       (x, w, y, i) ──▶ tile = w_tiles.load([i + 1])
//!     values:      (x, w, i, tile) ──▶ y = x * tile
//! ```
//!
//! The steps of a [carry axis](crate::initialization#carry-axes) share an output window, so they read what earlier
//! steps stored. A normalized kernel starts every step from zeros instead, after checking that all steps but the first
//! one only add to the window.
//!
//! Building a kernel from a program over values evaluates the program and stores its results. A transposed program
//! extends the cotangent of each slice of a window with zeros to the whole window and adds up these arrays. The kernel
//! stores each of them to its slice instead, so the work does not grow with the number of slices times the size of the
//! window. For example, this is what it does for two slices of `x[0..4]`:
//!
//! ```text
//!     program over values                        kernel
//!     first  = zeros(4) with [0..2] = a    ──▶   write a to cx[0..2]
//!     second = zeros(4) with [2..4] = b    ──▶   write b to cx[2..4]
//!     cx     = first + second
//! ```
//!
//! A kernel that stores several such blocks for an output stores each of them as soon as it is known. It also moves
//! loads of windows and tiles next to their first use, so it does not hold all of them at once. Loads with a runtime
//! check and loads inside conditions or loops stay in place. Any other kernel keeps the order of the program and stores
//! its results at the end. Depending on the compiler, this order can be faster for a few large blocks.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use ryft_core::{
    AddOperation, AndOperation, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceDischarge, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayReferenceTransformPath,
    ArraySliceAxis, ArrayType, Atom, AtomId, BroadcastOperation, CompareOperation, ComparisonDirection,
    ConcatenateOperation, ConditionOperation, ConstantOperation, ConvertElementTypeOperation, DataType,
    DimensionBounds, DimensionToScalarOperation, DimensionType, DimensionValue, DynamicSliceOperation, EagerContext,
    EffectClass, FlatProgram, Instruction, MAX_DIMENSION_EXTENT, Operation, PadOperation, PartialEvaluationOutput,
    Placeholder, ProgramBuilder, ProgramError, ReferenceAccessMode, ReferenceAnalysis, ReferenceDischargeTarget,
    ReferenceEffect, ReferenceReadOperation, ReferenceRoot, ReferenceSource, ReferenceViewOverlap,
    ReferenceWriteOperation, Region, RegionArena, RegionId, RegionRef, ReshapeOperation, ResidualInputSource,
    SelectOperation, SliceOperation, Type, Typed, TypedProgram, ValueId, ZeroOperation,
};

use crate::authoring::{full_mask_type, scalar_for_type};
use crate::calls::{KernelCallOperation, KernelDefinition, KernelError, KernelParameter};
use crate::grids::Grid;
use crate::indexing::{TileLoadOperation, TileStoreOperation};
use crate::initialization::WindowQualification;
use crate::mappings::{BlockMapping, BlockStart, BoundaryPolicy};
use crate::memory::{MaskedLoadOperation, WindowMaskOperation};
use crate::operations::{KernelExtension, KernelOperation};
use crate::transforms::KernelTransformError;
use crate::validation::KernelParameterAccess;

/// Program over the operations `O` with flat inputs and outputs.
pub(crate) type ValueProgram<O> = FlatProgram<EagerContext<ArrayIrValue<Array>, O>>;

/// Kernel body, or a program derived from one, that contains only array IR operations.
pub(crate) type PortableProgram = ValueProgram<ArrayIrOperation<Array>>;

/// Builder of the regions of a kernel body.
pub(crate) type KernelBuilder<Extension> = ProgramBuilder<ArrayIrValue<Array>, KernelOperation<Extension>>;

/// Kernel whose memory accesses are separate from its computation. Refer to the [module documentation](self).
pub(crate) struct NormalizedKernel<Extension: KernelExtension> {
    /// Call of the original kernel, except that a differentiated input whose tiles the body loads has a parameter for
    /// each window that holds some of these tiles.
    call: KernelCallOperation,

    /// Position among the parameters of the original kernel for each parameter of [`Self::call`].
    sources: Vec<usize>,

    /// Load to restore for each window whose tiles the value program reads with dynamic slices.
    tile_accesses: BTreeMap<usize, TileLoadOperation>,

    /// Loads outside of array IR. The program takes the inputs of the normalized body. It reads only inputs that are
    /// not differentiated, but it can use the window masks of all parameters.
    loads: ValueProgram<KernelOperation<Extension>>,

    /// Rest of the body, which takes the parameters and coordinates of [`Self::call`] followed by the outputs of
    /// [`Self::loads`].
    body: PortableProgram,
}

impl<Extension: KernelExtension> NormalizedKernel<Extension> {
    /// Normalizes the body of `definition`.
    ///
    /// # Parameters
    ///
    ///   - `selected`: Positions of the differentiated inputs among the read-only parameters.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] if a differentiated input has no supported representation as
    /// windows or loop slices and [`KernelTransformError::Kernel`] if a load cannot be converted or an operation
    /// outside of array IR remains.
    pub(crate) fn new(
        definition: &KernelDefinition<Extension>,
        selected: &[usize],
    ) -> Result<Self, KernelTransformError> {
        let call = definition.operation();
        let (inputs, _) = parameter_positions(call);
        let mut parameters = Vec::with_capacity(call.parameters().len());
        let mut sources = Vec::with_capacity(call.parameters().len());
        let mut tiles = BTreeMap::new();
        for (index, parameter) in call.parameters().iter().enumerate() {
            let windows = match selected.iter().find(|&&input| inputs[input] == index) {
                None => Vec::new(),
                Some(input) => tile_windows(definition, index).map_err(|error| match error {
                    KernelTransformError::Unsupported { message } => KernelTransformError::Unsupported {
                        message: format!(
                            "a kernel cannot be differentiated with respect to input {input} because {message}"
                        ),
                    },
                    error => error,
                })?,
            };

            if windows.is_empty() {
                parameters.push(parameter.clone());
            }

            for TileWindow { mapping, loads } in windows {
                tiles.extend(loads.into_iter().map(|(load, transforms)| (load, (parameters.len(), transforms))));
                parameters.push(parameter.clone().with_mapping(mapping)?);
            }

            sources.resize(parameters.len(), index);
        }

        let call = KernelCallOperation::from_parts(
            call.grid().clone(),
            parameters,
            call.coordinate_types().to_vec(),
            Vec::new(),
        )?;
        let body = unmasked_body(definition, &call, &sources, &tiles).map_err(KernelError::from)?;
        let selected = selected.iter().map(|&input| inputs[input]).collect::<Vec<_>>();
        let selected = (0..sources.len()).filter(|&window| selected.contains(&sources[window])).collect::<Vec<_>>();
        let mut tile_accesses = BTreeMap::new();
        let (loads, body) =
            split_loads(&body, &call, &sources, &selected, &mut tile_accesses).map_err(KernelError::from)?;

        Ok(Self { call, sources, tile_accesses, loads, body })
    }

    /// Returns the call of the original kernel with a parameter for each window. The windows of one original parameter
    /// follow each other.
    pub(crate) fn call(&self) -> &KernelCallOperation {
        &self.call
    }

    /// Returns the windows of the original parameter at `index` as positions among the parameters of [`Self::call`].
    pub(crate) fn windows(&self, index: usize) -> Vec<usize> {
        (0..self.sources.len()).filter(|&window| self.sources[window] == index).collect()
    }

    /// Returns the original input position of a read-only window.
    pub(super) fn input_index(&self, window: usize) -> usize {
        input_index(&self.call, &self.sources, window)
    }

    /// Returns the tile load of `window` if the program over values slices it at a dynamic position.
    pub(super) fn tile_access(&self, window: usize) -> Option<&TileLoadOperation> {
        self.tile_accesses.get(&window)
    }

    /// Returns the parameter of a derived kernel through which it reads all windows of the original parameter at
    /// `index` from a single array of type `r#type`.
    pub(crate) fn input(&self, index: usize, r#type: ArrayType) -> Result<DerivedInput, KernelError> {
        let windows = self.windows(index);
        let window = &self.call.parameters()[windows[0]];
        let mapping = if windows.len() == 1 || self.tile_access(windows[0]).is_some() {
            window.mapping().clone()
        } else {
            BlockMapping::whole_array(self.call.coordinate_types(), r#type.static_dimensions().unwrap())?
        };
        let parameter = KernelParameter::new(r#type, KernelParameterAccess::ReadOnly, mapping)?;
        Ok(DerivedInput { windows, parameter })
    }

    /// Returns the body as a program that returns the final contents of every write-only window. The program takes the
    /// read-only parameters of [`Self::call`] in order, followed by the grid coordinates and the outputs of the
    /// separate loads.
    ///
    /// The write-only windows start from zeros at every grid point. If the steps of a carry axis share a window, then
    /// each of them returns only what it adds to that window, and the sum over all steps is the final contents. This
    /// returns an error if a later step does anything else with the results of the steps before it.
    ///
    /// # Parameters
    ///
    ///   - `windows`: Positions among the read-only parameters that the program takes as values holding the whole
    ///     window. A window that may extend past its array is always a value, because a program over values has no
    ///     masked loads. So is each of several windows of one input, because a derived kernel has a single reference
    ///     to that input. Loops also take the arrays that they slice as values. All other read-only parameters
    ///     remain references.
    pub(crate) fn value_program(&self, windows: &[usize]) -> Result<PortableProgram, ProgramError> {
        let parameters = self.call.parameters();
        let (inputs, outputs) = parameter_positions(&self.call);

        // Allocations inside the body are discharged too, so the only remaining references are read-only parameters.
        let mut targets = self.body.reference_discharge_targets(0)?;
        targets.retain(|target| match target {
            ReferenceDischargeTarget::External(ReferenceSource::Input { index }) => {
                self.tile_access(*index).is_some()
                    || parameters[*index].mapping().boundary_policy() == BoundaryPolicy::Masked
                    || self.windows(self.sources[*index]).len() > 1
                    || inputs.binary_search(index).map_or(true, |input| windows.contains(&input))
            }
            ReferenceDischargeTarget::External(ReferenceSource::Capture { .. })
            | ReferenceDischargeTarget::Internal { .. } => true,
        });
        let (body, _, _, bindings) = self
            .body
            .clone()
            .partially_discharge_references::<ArrayReferenceDischarge>(0, &targets)?
            .into_parts();

        // The body never stores to some windows (e.g., to empty ones).
        let output_index = |index: usize| {
            let source = ReferenceSource::Input { index };
            bindings.iter().find(|binding| binding.source() == source).unwrap().output_index()
        };

        // The first step of a carry axis stores to its window before it reads it. If every later step only adds to it,
        // then starting from zeros gives what each step contributes to the final contents.
        for (position, &index) in outputs.iter().enumerate() {
            let qualification = WindowQualification::new(self.call.grid(), &parameters[index], true);
            let carry_axis = qualification.carry_axis(parameters[index].access());
            let (Some(axis), Some(output)) = (carry_axis, output_index(index)) else { continue };

            // Partial evaluation decides the conditions that distinguish the first step from the later ones, whose
            // coordinates are at least 1.
            let mut input_types = body.input_types().into_owned();
            let step_type = &mut input_types[parameters.len() + axis];
            let upper_bound = <&DimensionType>::try_from(&*step_type)?.bounds().upper();
            *step_type = DimensionType::new("step", DimensionBounds::new(1, upper_bound)?).into();
            let later_steps = rewrite_region(body.entry_region_ref(), input_types, &mut |_, _, _, _| Ok(None))?;
            let later_steps = later_steps.partition(&vec![false; body.input_count()])?;
            let program = later_steps.residual_program();
            let input = |index: usize| {
                let source = ResidualInputSource::UnknownInput(index);
                let position = later_steps.residual_inputs().iter().position(|&candidate| candidate == source)?;
                Some(program.input_ids()[position])
            };

            // A window mask of this output selects all elements of its part of the window that matter.
            let window_type = parameters[index].referent_type();
            let mut window_masks = BTreeMap::new();
            for (position, mask) in self.loads.output_ids().iter().enumerate() {
                let is_producer = |instruction: &&Instruction<_>| instruction.outputs().contains(mask);
                if let Some(producer) = self.loads.instructions().iter().find(is_producer)
                    && let KernelOperation::WindowMask(operation) = producer.operation()
                    && producer.inputs()[0] == self.loads.input_ids()[index]
                    && let Some(mask) = input(self.loads.input_count() + position)
                {
                    let indices = producer.inputs()[1..].iter().map(|&index| ValueId::new(self.loads.entry(), index));
                    let indices = indices.collect::<Vec<_>>();
                    let path = ArrayReferenceTransformPath::from_transforms(operation.transforms(), &indices)?;
                    window_masks.extend(path.root_slice_axes(window_type).map(|part| (mask, part)));
                }
            }

            let accumulated = match input(index) {
                Some(contents) => accumulated_output(program.entry_region_ref(), contents, &window_masks)?,
                None => None,
            };

            if accumulated.map(PartialEvaluationOutput::Unknown) != Some(later_steps.outputs()[output]) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "kernel pushforwards and transposes require that the steps of grid axis {axis} after the first \
                         one only add to output {position} (e.g., with `accumulate`) and do not use its contents in \
                         another way, and that any loop that adds to it is unrolled with `#[unroll]`",
                    ),
                });
            }
        }

        let mut builder = ProgramBuilder::new();
        let body_inputs = body
            .input_types()
            .iter()
            .enumerate()
            .map(|(index, r#type)| match r#type {
                ArrayIrType::Array(r#type) if outputs.contains(&index) => {
                    let zero = ArrayOperation::Zero(ZeroOperation::new(r#type.clone()));
                    Ok(builder.add_instruction(ArrayIrOperation::Array(zero), vec![], vec![], None)?[0])
                }
                r#type => Ok(builder.add_input(r#type.clone())),
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;
        let results = builder.splice_program(&body, &body_inputs)?;

        let output_windows = outputs
            .iter()
            .map(|&index| output_index(index).map_or(body_inputs[index], |output| results[output]))
            .collect::<Vec<_>>();
        let output_count = output_windows.len();
        let input_count = body.input_count() - output_count;

        builder.build(output_windows, vec![Placeholder; input_count], vec![Placeholder; output_count])
    }

    /// Builds a kernel that evaluates `values` at each point of `grid` and stores its outputs. If the steps of a carry
    /// axis share the window of an output, then the first step stores zeros to it and every step adds its block. The
    /// kernel also adds its blocks to the contents of a read-write parameter.
    ///
    /// # Parameters
    ///
    ///   - `grid`: Grid with the axes of the original one, whose execution can differ.
    ///   - `inputs`: Read-only parameters. The separate loads use the first one with a given window in place of the
    ///     original. It must hold the same array if they read it.
    ///   - `outputs`: Parameter for each output of `values`, along with the position of the window in [`Self::call`]
    ///     that it belongs to. The parameter can have additional leading axes with blocks of extent 1.
    ///   - `values`: Program that takes the windows of `inputs` in order, followed by the grid coordinates and the
    ///     outputs of the separate loads. It takes each window either as a reference or as a value that holds the whole
    ///     window. A window of an input with several of them must be a value.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelError`] if the new call or body is invalid, or if the result needs the window mask of a
    /// parameter that has no equal window in the new call.
    pub(crate) fn with_value_program(
        &self,
        grid: Grid,
        inputs: &[DerivedInput],
        outputs: &[(usize, KernelParameter)],
        values: &PortableProgram,
    ) -> Result<KernelDefinition<Extension>, KernelError> {
        let parameters = inputs.iter().map(|input| &input.parameter).chain(outputs.iter().map(|(_, output)| output));
        let call = KernelCallOperation::from_parts(
            grid,
            parameters.cloned().collect(),
            self.call.coordinate_types().to_vec(),
            Vec::new(),
        )?;
        let values = values.map_operations(|operation| Ok(KernelOperation::Portable(operation.clone())))?;

        let mut builder = KernelBuilder::new();
        let body_inputs =
            call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let (references, coordinates) = body_inputs.split_at(call.parameters().len());
        let (sources, destinations) = references.split_at(inputs.len());

        // Some windows have no equal in the new call (e.g., that of an output without a derivative). An additional
        // input stands for each of them until it is known whether the result needs its window mask.
        let mut missing_windows = Vec::new();
        let mut load_inputs = Vec::with_capacity(self.loads.input_count());
        for (window, parameter) in self.call.parameters().iter().enumerate() {
            let source = inputs.iter().position(|input| input.windows == [window]).map(|input| sources[input]);
            let destination = || {
                let rank = parameter.r#type().rank();
                let is_equal =
                    |(other, output): &(usize, KernelParameter)| *other == window && output.r#type().rank() == rank;
                outputs.iter().position(is_equal).map(|output| destinations[output])
            };
            load_inputs.push(source.or_else(destination).unwrap_or_else(|| {
                missing_windows.push(window);
                builder.add_input(parameter.body_type())
            }));
        }
        load_inputs.extend_from_slice(coordinates);

        // A derivative can have another type than its primal (e.g., without a layout), so infer the types again.
        let load_types = load_inputs.iter().map(|input| builder.atoms()[input.index()].r#type().into_owned()).collect();
        let loads = rewrite_region(self.loads.entry_region_ref(), load_types, &mut |_, _, _, _| Ok(None))?;
        let loaded = builder.splice_program(&loads, &load_inputs)?;

        let value_types = values.input_types();
        let mut value_inputs = Vec::with_capacity(value_types.len());
        let mut tiles = BTreeMap::new();
        for (input, &source) in inputs.iter().zip(sources) {
            for &window in &input.windows {
                value_inputs.push(if let Some(load) = self.tile_access(window) {
                    let atom = values.input_ids()[value_inputs.len()];
                    tiles.insert(atom, TileInput { input: self.input_index(window), load, padding: None });
                    source
                } else if input.windows.len() > 1 {
                    let mapping = self.call.parameters()[window].mapping();
                    load_tile(&mut builder, source, mapping, coordinates, &input.parameter)?
                } else if value_types[value_inputs.len()].is_reference() {
                    source
                } else {
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![source], None)?[0]
                });
            }
        }
        value_inputs.extend(coordinates.iter().chain(loaded.iter()));

        let entry = values.entry_region_ref();
        let mut stores = Vec::new();
        let mut reductions = BTreeMap::new();
        for (((window, output), &destination), &result) in outputs.iter().zip(destinations).zip(entry.output_ids()) {
            if output.access() == KernelParameterAccess::ReadWrite
                && let Some(load) = self.tile_access(*window)
            {
                let input = self.input_index(*window);
                reductions.insert(result, TileReduction { input, load, destination });
                continue;
            }

            let leading_axis =
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
            let leading_axis_count = output.r#type().rank() - self.call.parameters()[*window].r#type().rank();
            let leading_axes = vec![leading_axis; leading_axis_count];
            let carry_axis = WindowQualification::new(call.grid(), output, true).carry_axis(output.access());
            let first_step = carry_axis.map(|axis| coordinates[axis]);
            let has_contents = carry_axis.is_some() || output.access() == KernelParameterAccess::ReadWrite;

            let mut blocks = output_blocks(entry, result, output, &leading_axes, has_contents)?;
            blocks[0].needs_zeros |= carry_axis.is_some();
            stores
                .extend(blocks.into_iter().map(|block| (output, destination, leading_axes.clone(), first_step, block)));
        }

        let reductions = tile_reductions(entry, reductions, &BTreeSet::new())?;

        // The program over values cannot read an output, so its instructions can run between the stores.
        let mut atoms = entry.input_ids().iter().copied().zip(value_inputs).collect::<BTreeMap<_, _>>();
        for (index, atom) in entry.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                atoms.insert(AtomId::new(index), builder.add_constant(value.clone()));
            }
        }

        for position in 0..=entry.instructions().len() {
            for (output, destination, leading_axes, first_step, block) in &stores {
                if block.position == position {
                    if block.needs_zeros {
                        store_zeros(&mut builder, output, *destination, *first_step, leading_axes)?;
                    }
                    store_block(&mut builder, output, *destination, block, &atoms)?;
                }
            }

            let Some(instruction) = entry.instructions().get(position) else { break };
            let updates = instruction
                .outputs()
                .iter()
                .enumerate()
                .filter_map(|(slot, output)| Some((slot, *reductions.get(output)?)))
                .collect::<BTreeMap<_, _>>();
            let is_loop = matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)));
            if !is_loop && let Some(sum) = updates.get(&0) {
                // Only a leaf of the sum writes a tile. Its additions and the slice that discards the padding
                // have no remaining uses.
                if matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)))
                ) {
                    let inputs = instruction.inputs().iter().map(|input| atoms[input]).collect::<Vec<_>>();
                    sum.store(&mut builder, instruction, sum.destination, &inputs)?;
                }
                continue;
            }

            let mut inputs = instruction.inputs().iter().map(|input| atoms[input]).collect::<Vec<_>>();

            // A padded array in the program over values stands for the original reference and a scalar fill. Only
            // a slice of that array reads memory. Follow the pair across the loop boundary, including through loops
            // that the transpose adds to recompute primal values.
            let accesses = instruction
                .inputs()
                .iter()
                .enumerate()
                .filter_map(|(index, input)| Some((index, *tiles.get(input)?)))
                .collect::<BTreeMap<_, _>>();
            let regions = if accesses.is_empty() && updates.is_empty() {
                let regions = instruction.regions().iter().map(|&region| Ok(entry.with_id(region)?.to_program()));
                regions.collect::<Result<Vec<_>, ProgramError>>()?
            } else if is_loop {
                let regions = tile_loop_regions(&builder, entry, instruction, &mut inputs, &accesses, &updates)?;
                for (index, tile) in accesses {
                    tiles.insert(instruction.outputs()[index], tile);
                }
                regions
            } else {
                let mut tile = *accesses.values().next().unwrap();
                if accesses.len() != 1 || !accesses.contains_key(&0) {
                    return Err(tile.unsupported().into());
                }
                if let Some(padding) = tile.padding {
                    let value = tile.read(&mut builder, entry, instruction, &inputs, padding)?;
                    atoms.insert(instruction.outputs()[0], value);
                    continue;
                }

                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read))
                        if read.transforms().is_empty() => {}
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_)))
                        if !tile.load.transforms().is_empty() => {}
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Pad(pad)))
                        if tile.matches(pad) =>
                    {
                        tile.padding = Some(inputs[1])
                    }
                    _ => return Err(tile.unsupported().into()),
                }
                let output = instruction.outputs()[0];
                tiles.insert(output, tile);
                atoms.insert(output, inputs[0]);
                continue;
            };
            let regions = regions.into_iter().map(|region| builder.import_program(region)).collect();
            let (operation, provenance) = (instruction.operation().clone(), instruction.provenance().clone());
            let results = builder.add_instruction(operation, regions, inputs, Some(provenance))?;
            atoms.extend(instruction.outputs().iter().copied().zip(results.iter().copied()));
        }

        let input_count = builder.input_ids().len();
        let body = concatenated_updates(&builder.build(vec![], vec![Placeholder; input_count], vec![])?)?;
        let body = without_unused_loads(body)?;
        let used = body.entry_region().instructions().iter().flat_map(|instruction| instruction.inputs());
        let used = used.collect::<BTreeSet<_>>();
        let missing_inputs = body.input_ids()[body_inputs.len()..].iter();
        if let Some((window, _)) =
            missing_windows.into_iter().zip(missing_inputs).find(|(_, input)| used.contains(input))
        {
            let parameter = &self.call.parameters()[window];
            let r#type = parameter.r#type();
            let message = match parameter.access() {
                KernelParameterAccess::ReadOnly => format!(
                    "kernel pushforwards and transposes support tiles of an input of type `{type}` with a padding \
                     other than zero only if the body loads them from a single window of the input, and a transpose \
                     that is not part of a pullback also requires that no two grid points share this window",
                ),
                _ => format!(
                    "kernel pushforwards and transposes do not support the window mask of an output of type `{type}` \
                     that is not selected or has no tangent",
                ),
            };
            return Err(ProgramError::UnsupportedOperation { message }.into());
        }

        let body = body.with_boundary(&(0..body_inputs.len()).collect::<Vec<_>>(), &[])?;

        // If an output has several blocks, then run each load of an input right before the first instruction that
        // uses it, so that the kernel does not hold all loaded tiles at the same time. Whatever only loads use (e.g.,
        // indices and masks) moves along with them. This changes no value because the inputs are immutable. A load of
        // an output is next to its use already, and everything else keeps its order.
        let body = if stores.len() > outputs.len() {
            let entry = body.entry_region();
            let mut first_uses = vec![usize::MAX; entry.atoms().len()];
            let mut has_fixed_use = vec![false; entry.atoms().len()];
            let mut instructions = entry.instructions().iter().cloned().enumerate().collect::<Vec<_>>();
            for (position, instruction) in instructions.iter_mut().rev() {
                let outputs = instruction.outputs();
                let is_load = !instruction.operation().effects().reference_effects().is_empty();
                let is_movable = instruction.regions().is_empty()
                    && has_only_loads(instruction)
                    && (is_load || !outputs.iter().any(|output| has_fixed_use[output.index()]));
                if is_movable && let Some(first_use) = outputs.iter().map(|output| first_uses[output.index()]).min() {
                    *position = first_use;
                }

                for input in instruction.inputs() {
                    first_uses[input.index()] = first_uses[input.index()].min(*position);
                    has_fixed_use[input.index()] |= !is_movable;
                }
            }

            // The sort is stable, so instructions that move to the same position remain in order and in front of the
            // one that uses them.
            instructions.sort_by_key(|&(position, _)| position);
            let instructions = instructions.into_iter().map(|(_, instruction)| instruction).collect();
            let (atoms, input_ids) = (entry.atoms().to_vec(), entry.input_ids().to_vec());
            with_entry_region(&body, Region::new(atoms, input_ids, vec![], instructions))?
        } else {
            body
        };

        with_masked_reads(&KernelDefinition::new(call, body)?)
    }
}

/// Reference in a derived kernel that replaces a whole array in the program over values.
#[derive(Clone, Copy)]
struct TileInput<'a> {
    /// Position of the input in the original kernel, before splitting it into windows.
    input: usize,

    /// Original tile load whose block shape and transforms determine how to read each slice.
    load: &'a TileLoadOperation,

    /// Padding value in the rebuilt entry region once the input has been padded. A tangent load can have
    /// different padding from its primal.
    padding: Option<AtomId>,
}

impl TileInput<'_> {
    fn matches(&self, pad: &PadOperation<ArrayType>) -> bool {
        pad.edge_padding_low().iter().all(|&size| size == 0)
            && pad.interior_padding().iter().all(|&size| size == 0)
            && pad
                .edge_padding_high()
                .iter()
                .map(|&size| size as usize)
                .eq(self.load.block_shape().iter().copied())
    }

    /// Recreates a load from a slice of the padded input, at the point that computes the slice.
    fn read<Extension: KernelExtension>(
        &self,
        builder: &mut KernelBuilder<Extension>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        step: &Instruction<KernelOperation<Extension>>,
        inputs: &[AtomId],
        padding: AtomId,
    ) -> Result<AtomId, ProgramError> {
        if !matches!(
            step.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::DynamicSlice(_)))
        ) {
            return Err(self.unsupported());
        }

        let output = region.atoms()[step.outputs()[0].index()].r#type();
        let ArrayIrType::Array(array) = output.as_ref() else { return Err(self.unsupported()) };
        if array.static_dimensions().as_deref() != Some(self.load.block_shape()) {
            return Err(self.unsupported());
        }

        let mut arguments = vec![inputs[0]];
        arguments.extend(tile_starts(builder, &inputs[1..], self.input)?);
        arguments.push(padding);
        let types = arguments.iter().map(|id| builder.atoms()[id.index()].r#type().into_owned()).collect::<Vec<_>>();
        let load = self.load.clone().with_input_types(&types)?;
        if load.requires_runtime_assertion() {
            return Err(ProgramError::UnsupportedOperation {
                message: format!("rebuilding a tile load of input {} would introduce a new bounds check", self.input),
            });
        }

        stage(builder, step, load, arguments)
    }

    fn unsupported(&self) -> ProgramError {
        ProgramError::UnsupportedOperation {
            message: format!(
                "a derivative would materialize the whole array of input {}. Load only tiles of this input \
                 directly in the kernel or loop body",
                self.input,
            ),
        }
    }
}

/// Destination of the contributions from one tiled input. The transpose of a slice updates zeros at the original
/// start. Only that tile needs to be added, including when several loads select the same tile.
#[derive(Clone, Copy)]
struct TileReduction<'a> {
    /// Position in the original kernel of the input whose cotangent receives the tile updates.
    input: usize,

    /// Original tile load whose block shape, boundary policy, and transforms apply to each tile update.
    load: &'a TileLoadOperation,

    /// Reference that accumulates the tile updates. Inside a loop, this is the body input that carries the reference.
    destination: AtomId,
}

impl TileReduction<'_> {
    fn store<Extension: KernelExtension>(
        &self,
        builder: &mut KernelBuilder<Extension>,
        step: &Instruction<KernelOperation<Extension>>,
        destination: AtomId,
        inputs: &[AtomId],
    ) -> Result<(), ProgramError> {
        let ArrayIrType::Array(r#type) = builder.atoms()[inputs[1].index()].r#type().into_owned() else {
            return Err(self.unsupported());
        };

        if r#type.static_dimensions().as_deref() != Some(self.load.block_shape()) {
            return Err(self.unsupported());
        }

        let mut arguments = vec![destination];
        arguments.extend(tile_starts(builder, &inputs[2..], self.input)?);
        let tile = match r#type.data_type() {
            DataType::F32 => inputs[1],
            DataType::BF16 | DataType::F16 => {
                let convert =
                    ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false));
                stage(builder, step, convert, vec![inputs[1]])?
            }
            _ => return Err(self.unsupported()),
        };

        arguments.push(tile);

        let types = arguments.iter().map(|id| builder.atoms()[id.index()].r#type().into_owned()).collect::<Vec<_>>();
        let store = TileStoreOperation::new(self.load.block_shape().to_vec(), self.load.boundary_policy())?
            .with_transforms(self.load.transforms().to_vec())
            .with_reduce_sum()
            .with_input_types(&types)?;
        if store.requires_runtime_assertion() {
            return Err(self.unsupported());
        }

        builder.add_instruction(store, Vec::new(), arguments, Some(step.provenance().clone()))?;
        Ok(())
    }

    fn unsupported(&self) -> ProgramError {
        ProgramError::UnsupportedOperation {
            message: format!(
                "the cotangent of input {} cannot be written as a sum of tile updates, so provide a derivative rule",
                self.input,
            ),
        }
    }
}

/// Follows each cotangent back to the updates or loops that produce it. Within each loop, follow the sum back to its
/// incoming value and the updates that it adds. Transposing the padding takes a prefix and may pad it with zero
/// elements. A second use of an intermediate would still need its array and prevents this replacement.
fn tile_reductions<'a, Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    mut sums: BTreeMap<AtomId, TileReduction<'a>>,
    carries: &BTreeSet<AtomId>,
) -> Result<BTreeMap<AtomId, TileReduction<'a>>, ProgramError> {
    if sums.is_empty() {
        return Ok(sums);
    }

    let mut uses = vec![0; region.atoms().len()];
    for &input in region.instructions().iter().flat_map(Instruction::inputs).chain(region.output_ids()) {
        uses[input.index()] += 1;
    }

    let producers = region.region().instruction_by_output();
    let is_zero = |id: AtomId| {
        producers[id.index()].is_some_and(|index| {
            let producer = &region.instructions()[index];
            producer.outputs().len() == 1 && producer.operation().is_zero(0)
        })
    };

    let mut pending = sums.keys().copied().collect::<Vec<_>>();
    while let Some(value) = pending.pop() {
        if is_zero(value) {
            sums.remove(&value);
            continue;
        }

        let sum = sums[&value];
        if uses[value.index()] != 1 {
            return Err(sum.unsupported());
        }

        if carries.contains(&value) && sum.destination == value {
            continue;
        }

        let index = producers[value.index()].ok_or_else(|| sum.unsupported())?;
        let step = &region.instructions()[index];
        let inputs = step.inputs();
        let KernelOperation::Portable(operation) = step.operation() else { return Err(sum.unsupported()) };
        let terms = match operation {
            ArrayIrOperation::Array(ArrayOperation::Add(_)) => inputs,
            ArrayIrOperation::While(_) if carries.is_empty() => {
                let slot = step.outputs().iter().position(|&output| output == value).unwrap();
                if !is_zero(inputs[slot]) {
                    return Err(sum.unsupported());
                }
                continue;
            }
            ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)) if is_zero(inputs[0]) => {
                continue;
            }
            ArrayIrOperation::Array(ArrayOperation::Slice(slice))
                if carries.is_empty()
                    && slice.start_indices().iter().all(|&start| start == 0)
                    && slice.strides().iter().all(|&stride| stride == 1) =>
            {
                &inputs[..1]
            }
            ArrayIrOperation::Array(ArrayOperation::Pad(pad))
                if carries.is_empty()
                    && pad.edge_padding_low().iter().chain(pad.edge_padding_high()).all(|&size| size == 0)
                    && pad.interior_padding().iter().all(|&size| size == 0) =>
            {
                &inputs[..1]
            }
            ArrayIrOperation::Array(ArrayOperation::Reshape(_))
                if carries.is_empty() && !sum.load.transforms().is_empty() =>
            {
                &inputs[..1]
            }
            _ => return Err(sum.unsupported()),
        };

        for &term in terms {
            sums.insert(term, sum);
            pending.push(term);
        }
    }

    for &carry in carries {
        if !sums.contains_key(&carry) {
            return Err(ProgramError::UnsupportedOperation {
                message: "a loop must add each tile update to the previous cotangent".to_owned(),
            });
        }
    }

    Ok(sums)
}

/// Replaces the padded inputs of a loop by references. A non-constant padding value that the loop does not already
/// carry becomes an invariant input. Keep constants in the body to avoid extra loop state.
fn tile_loop_regions<Extension: KernelExtension>(
    builder: &KernelBuilder<Extension>,
    entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    instruction: &Instruction<KernelOperation<Extension>>,
    inputs: &mut Vec<AtomId>,
    accesses: &BTreeMap<usize, TileInput<'_>>,
    updates: &BTreeMap<usize, TileReduction<'_>>,
) -> Result<Vec<ValueProgram<KernelOperation<Extension>>>, ProgramError> {
    /// Source of a tile load's padding value in the rebuilt loop body.
    enum Padding {
        /// Constant inserted directly into the body.
        Constant(Array),

        /// Position of an invariant loop input, reusing an existing input when possible.
        Input(usize),
    }

    let body = entry.with_id(instruction.regions()[1])?;
    let original_count = inputs.len();
    let mut sums = BTreeMap::new();
    let mut carries = BTreeSet::new();
    for (&slot, &update) in updates {
        inputs[slot] = update.destination;
        carries.insert(body.input_ids()[slot]);
        sums.insert(body.output_ids()[slot], TileReduction { destination: body.input_ids()[slot], ..update });
    }

    let sums = tile_reductions(body, sums, &carries)?;

    let mut fills = BTreeMap::new();
    for (&index, tile) in accesses {
        let input = body.input_ids()[index];
        if input != body.output_ids()[index] {
            return Err(tile.unsupported());
        }

        let padding = tile.padding.ok_or_else(|| tile.unsupported())?;
        let fill = if let Some(value) = constant_array(builder.atoms(), builder.instructions(), padding)? {
            Padding::Constant(value)
        } else {
            let position = inputs.iter().enumerate().position(|(index, &value)| {
                value == padding && (index >= original_count || body.input_ids()[index] == body.output_ids()[index])
            });
            Padding::Input(position.unwrap_or_else(|| {
                inputs.push(padding);
                inputs.len() - 1
            }))
        };

        fills.insert(input, fill);
    }

    let types = inputs.iter().map(|input| builder.atoms()[input.index()].r#type().into_owned()).collect::<Vec<_>>();
    let mut regions = Vec::with_capacity(2);
    for source in [entry.with_id(instruction.regions()[0])?, body] {
        let tiles = accesses.iter().map(|(&slot, tile)| (source.input_ids()[slot], tile)).collect::<BTreeMap<_, _>>();
        let mut program = rewrite_region(source, types.clone(), &mut |builder, region, step, inputs| {
            if region != source.id() {
                return Ok(None);
            }

            if region == body.id()
                && let [result] = step.outputs()
                && let Some(sum) = sums.get(result)
            {
                let slot = body.input_ids().iter().position(|&id| id == sum.destination).unwrap();
                let destination = builder.input_ids()[slot];
                if matches!(
                    step.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::DynamicUpdateSlice(_)))
                ) {
                    sum.store(builder, step, destination, inputs)?;
                }

                return Ok(Some(vec![destination]));
            }

            let mut uses = step.inputs().iter().enumerate().filter_map(|(index, id)| Some((index, tiles.get(id)?)));
            let Some((index, tile)) = uses.next() else {
                return Ok(None);
            };

            if index != 0 || uses.next().is_some() || region != body.id() {
                return Err(tile.unsupported());
            }

            let padding = match &fills[&step.inputs()[0]] {
                Padding::Constant(value) => builder.add_constant(ArrayIrValue::Array(value.clone())),
                Padding::Input(position) => builder.input_ids()[*position],
            };

            Ok(Some(vec![tile.read(builder, body, step, inputs, padding)?]))
        })?;

        if source.id() == body.id() && inputs.len() > original_count {
            let outputs = [program.output_ids(), &program.input_ids()[original_count..]].concat();
            let region = Region::new(
                program.atoms().to_vec(),
                program.input_ids().to_vec(),
                outputs,
                program.instructions().to_vec(),
            );

            program = with_entry_region(&program, region)?;
        }

        regions.push(program);
    }

    Ok(regions)
}

/// Recovers the original dimensions without narrowing a start or introducing another runtime check. A constant start
/// may already have been folded by partial evaluation.
fn tile_starts<Extension: KernelExtension>(
    builder: &mut KernelBuilder<Extension>,
    starts: &[AtomId],
    input: usize,
) -> Result<Vec<AtomId>, ProgramError> {
    let mut dimensions = Vec::with_capacity(starts.len());
    for &start in starts {
        let producer = builder.instructions().iter().rev().find(|step| step.outputs().contains(&start));
        if let Some(step) = producer
            && matches!(step.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)))
        {
            dimensions.push(step.inputs()[0]);
        } else if let Some(value) = constant_array(builder.atoms(), builder.instructions(), start)?
            && let [value] = value.elements::<i64>()?.as_slice()
            && let Ok(value) = usize::try_from(*value)
        {
            dimensions.push(builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(value)?)));
        } else {
            return Err(ProgramError::UnsupportedOperation {
                message: format!("a derivative of input {input} cannot recover the start of a tile from its slice"),
            });
        }
    }
    Ok(dimensions)
}

/// Read-only parameter of a derived kernel.
pub(crate) struct DerivedInput {
    /// Windows that the kernel reads from the parameter, as positions among the parameters of the normalized kernel.
    /// The parameter keeps the original mapping for a loop or a single window and otherwise holds the whole array.
    windows: Vec<usize>,

    /// Parameter of the derived kernel.
    parameter: KernelParameter,
}

impl DerivedInput {
    /// Returns the type of the whole array.
    pub(crate) fn r#type(&self) -> Cow<'_, ArrayType> {
        self.parameter.r#type()
    }
}

/// Tile load from a differentiated input.
struct LoadedTile {
    /// Output of the load, which is in the entry region of the body.
    output: AtomId,

    /// Window of the array that the load reads.
    window: BlockMapping,

    /// Start of [`Self::window`] along each axis.
    starts: Vec<BlockStart>,

    /// Transforms of the load, which remove axes along which [`Self::window`] has one element.
    transforms: Vec<ArrayReferenceTransform>,
}

/// Window of a differentiated input that contains some of the tiles that the body loads.
struct TileWindow {
    /// Mapping of the window.
    mapping: BlockMapping,

    /// Output of each load of such a tile and the transforms that select the tile in the window.
    loads: Vec<(AtomId, Vec<ArrayReferenceTransform>)>,
}

/// Term of an output of a program over values, which a kernel stores to the part of the window that it fills.
#[derive(Debug, PartialEq)]
struct OutputBlock {
    /// Value of the elements in this part of the window. The shape of the part can lack axes of extent 1.
    value: AtomId,

    /// Path from the output reference to this part. Its bindings belong to the program over values.
    path: ArrayReferenceTransformPath,

    /// Number of instructions of the program over values that run before the store.
    position: usize,

    /// Whether the kernel stores zeros to the whole window before this block.
    needs_zeros: bool,

    /// Whether the kernel adds the block to the contents of the window instead of replacing them.
    is_added: bool,
}

/// Returns the positions of the read-only parameters of `call`, which are its inputs, and those of all other
/// parameters, which are its outputs.
pub(crate) fn parameter_positions(call: &KernelCallOperation) -> (Vec<usize>, Vec<usize>) {
    (0..call.parameters().len())
        .partition(|&index| call.parameters()[index].access() == KernelParameterAccess::ReadOnly)
}

/// Counts each original input once, at its last window, skipping any intervening outputs.
fn input_index(call: &KernelCallOperation, sources: &[usize], window: usize) -> usize {
    (0..window)
        .filter(|&index| {
            sources[index] != sources[index + 1] && call.parameters()[index].access() == KernelParameterAccess::ReadOnly
        })
        .count()
}

/// Returns the parameters of `definition` that `reference`, which may belong to a nested region, can refer to.
fn referenced_parameters<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    reference: ValueId,
) -> Vec<usize> {
    referenced_inputs(definition.references().analysis().analysis(), definition.body().entry(), reference)
}

/// Traces a reference through region input bindings to the inputs of `entry`.
fn referenced_inputs(analysis: &ReferenceAnalysis, entry: RegionId, reference: ValueId) -> Vec<usize> {
    let mut parameters = Vec::new();
    let mut roots = analysis.root_of(reference).into_iter().collect::<Vec<_>>();
    while let Some(root) = roots.pop() {
        match root {
            ReferenceRoot::RegionInput { region, input_index } if region == entry => parameters.push(input_index),
            ReferenceRoot::RegionInput { .. } => {
                // A region can be attached several times, with different references each time.
                let bindings = analysis.region_input_bindings().iter();
                let bindings = bindings.filter(|binding| analysis.root_of(binding.input()) == Some(root));
                roots.extend(bindings.map(|binding| binding.root()));
            }
            ReferenceRoot::Allocation { .. } | ReferenceRoot::Constant { .. } => {}
        }
    }
    parameters
}

/// Returns whether `instruction` has no effects other than loads, without regard to its regions.
fn has_only_loads<O: Operation<Type = ArrayIrType>>(instruction: &Instruction<O>) -> bool {
    let effects = instruction.operation().effects();
    !effects.declares(EffectClass::OrderedAssertion)
        && effects
            .reference_effects()
            .iter()
            .all(|effect| matches!(effect, ReferenceEffect::Access { mode: ReferenceAccessMode::Read, .. }))
}

/// Removes the loads whose results `program` does not use, along with everything that only they needed. Ordinary
/// simplification keeps every reference access because it may order other accesses, but here all loads read immutable
/// inputs. Writes and runtime checks remain.
pub(crate) fn without_unused_loads<O: Operation<Type = ArrayIrType>>(
    mut program: ValueProgram<O>,
) -> Result<ValueProgram<O>, ProgramError> {
    // Pruning drops the unused outputs of a condition, whose branches may contain the only uses of a load. Removing
    // a load can in turn leave an input of its branch unused, and thus also what the parent region computes for that
    // input. This terminates because every repetition removes work from the program and none is ever added.
    loop {
        program = program.into_simplified()?.into_pruned()?;

        let mut has_unused_loads = false;
        let mut regions = Vec::with_capacity(program.regions().len());
        for region in program.regions().iter() {
            let mut is_used = vec![false; region.atoms().len()];
            let inputs = region.instructions().iter().flat_map(|instruction| instruction.inputs());
            inputs.chain(region.output_ids()).for_each(|atom| is_used[atom.index()] = true);

            // Pruning keeps the whole state of a loop, so the loads in an unused loop are only removed along with it.
            let mut instructions = region.instructions().to_vec();
            instructions.retain(|instruction| {
                instruction.outputs().iter().any(|output| is_used[output.index()])
                    || !has_only_loads(instruction)
                    || !instruction.regions().iter().all(|&region| {
                        let region = program.region_ref(region).unwrap();
                        region.instructions_in_closure().all(|(_, instruction)| has_only_loads(instruction))
                    })
            });

            has_unused_loads |= instructions.len() < region.instructions().len();
            regions.push(Region::new(
                region.atoms().to_vec(),
                region.input_ids().to_vec(),
                region.output_ids().to_vec(),
                instructions,
            ));
        }
        if !has_unused_loads {
            return Ok(program);
        }

        // Extracting the entry region leaves the regions of the removed instructions behind.
        program = RegionRef::new(&RegionArena::from_regions(regions)?, program.entry())?.to_program();
    }
}

/// Recognizes a literal array, including the scalar zero that differentiation uses as tangent padding.
fn constant_array<Extension: KernelExtension>(
    atoms: &[Atom<ArrayIrValue<Array>>],
    instructions: &[Instruction<KernelOperation<Extension>>],
    atom: AtomId,
) -> Result<Option<Array>, ProgramError> {
    if let Atom::Constant(ArrayIrValue::Array(array)) = &atoms[atom.index()] {
        return Ok(Some(array.clone()));
    }
    let producer = instructions.iter().rev().find(|step| step.outputs().contains(&atom));
    match producer.map(Instruction::operation) {
        Some(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant)))) => {
            Ok(Some(constant.value().clone()))
        }
        Some(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(zero))))
            if zero.r#type().rank() == 0 =>
        {
            Ok(Some(scalar_for_type(Array::scalar(0f32)?, zero.r#type())?))
        }
        _ => Ok(None),
    }
}

/// Returns whether `atom` is an array whose bytes are known to equal `byte`. The byte 0 identifies zeros and,
/// for Boolean arrays, the byte 1 identifies `true`.
fn is_filled_with<Extension: KernelExtension>(builder: &KernelBuilder<Extension>, mut atom: AtomId, byte: u8) -> bool {
    let is_filled = |array: &Array| array.logical_bytes().iter().all(|&value| value == byte);
    loop {
        if let Atom::Constant(ArrayIrValue::Array(array)) = &builder.atoms()[atom.index()] {
            return is_filled(array);
        }
        let producer = builder.instructions().iter().find(|instruction| instruction.outputs().contains(&atom));
        let Some(producer) = producer else { return false };
        match producer.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                return is_filled(constant.value());
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))) => return byte == 0,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(_))) => {
                atom = producer.inputs()[0];
            }
            _ => return false,
        }
    }
}

/// Returns the windows of the read-only parameter at `index`. Tiles at grid-dependent positions get their own
/// windows, while table lookups and loads inside a loop keep the original window for slicing.
///
/// Tiles share the smallest window that contains them if, along each axis, their starts are either all constant or all
/// the same expression. For example, the tiles `[i, 0]` and `[i, 1]` of a matrix share a window that starts at tile
/// `[i, 0]`, while the tiles `[i]` and `[i + 1]` of a vector have separate windows. The message of a
/// [`KernelTransformError::Unsupported`] error is the reason why there are no such windows.
fn tile_windows<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    index: usize,
) -> Result<Vec<TileWindow>, KernelTransformError> {
    let unsupported = |message: &str| KernelTransformError::Unsupported { message: message.to_owned() };
    let body = definition.body();

    let mut groups = Vec::<Vec<LoadedTile>>::new();
    let mut has_sliced_loads = false;
    let mut has_other_accesses = false;
    for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
        let is_parameter =
            |&input: &AtomId| referenced_parameters(definition, ValueId::new(id.region(), input)).contains(&index);

        if !instruction.regions().is_empty() || !instruction.inputs().iter().any(is_parameter) {
            continue;
        }

        match instruction.operation() {
            KernelOperation::TileLoad(load) if id.region() == body.entry() => {
                let Some(window) = load_window(definition, index, load, instruction.inputs())? else {
                    has_sliced_loads = true;
                    continue;
                };
                let starts = (0..window.rank()).map(|axis| window.start(axis)).collect::<Result<Vec<_>, _>>();
                let starts = starts.map_err(KernelError::from)?;
                let output = instruction.outputs()[0];
                let tile = LoadedTile { output, window, starts, transforms: load.transforms().to_vec() };
                let shares_window = |tiles: &&mut Vec<LoadedTile>| {
                    tiles[0].starts.iter().zip(&tile.starts).all(|starts| {
                        matches!(starts, (BlockStart::Constant(_), BlockStart::Constant(_))) || starts.0 == starts.1
                    })
                };
                match groups.iter_mut().find(shares_window) {
                    Some(tiles) => tiles.push(tile),
                    None => groups.push(vec![tile]),
                }
            }
            KernelOperation::TileLoad(_) => {
                if !body.instructions().iter().any(|instruction| {
                    matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                        && instruction.regions()[1] == id.region()
                }) {
                    return Err(unsupported(
                        "a condition or a nested loop loads one of its tiles, so move the load into the outer \
                         loop body",
                    ));
                }
                has_sliced_loads = true;
            }
            _ => has_other_accesses = true,
        }
    }

    if (!groups.is_empty() || has_sliced_loads) && has_other_accesses {
        return Err(unsupported("the body loads tiles from it and also accesses it in another way"));
    }

    // The first window replaces the original reference for dynamic slices. Grid-dependent loads use separate windows
    // so their cotangents can be stored independently of the atomic additions for those slices.
    let mut windows = Vec::new();
    if has_sliced_loads && !groups.is_empty() {
        let mapping = definition.operation().parameters()[index].mapping().clone();
        windows.push(TileWindow { mapping, loads: Vec::new() });
    }

    for tiles in groups {
        windows.push(joined_window(definition, index, tiles)?);
    }

    Ok(windows)
}

/// Returns the smallest window that contains `tiles`, which [`tile_windows`] describes.
fn joined_window<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    index: usize,
    tiles: Vec<LoadedTile>,
) -> Result<TileWindow, KernelError> {
    // Tiles can only differ in the position along an axis if their starts are constant there.
    let mut block_shape = tiles[0].window.block_shape().to_vec();
    let mut offsets = vec![vec![0; block_shape.len()]; tiles.len()];
    let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
    let program = tiles[0].window.program();
    let inputs = program.input_types().iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
    let mut starts = builder.splice_program(program, &inputs)?.to_vec();
    for (axis, extent) in block_shape.iter_mut().enumerate() {
        let constant = |tile: &LoadedTile| match tile.starts[axis] {
            BlockStart::Constant(start) => Some(start),
            BlockStart::Varying(_) => None,
        };
        if let Some(start) = tiles.iter().filter_map(constant).min() {
            starts[axis] = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
            for (tile, offsets) in tiles.iter().zip(&mut offsets) {
                offsets[axis] = constant(tile).unwrap() - start;
            }
        }
        let limits = tiles.iter().zip(&offsets).map(|(tile, offsets)| offsets[axis] + tile.window.block_shape()[axis]);
        *extent = limits.max().unwrap();
    }

    let (input_count, output_count) = (inputs.len(), starts.len());
    let program = builder.build(starts, vec![Placeholder; input_count], vec![Placeholder; output_count])?;
    let mapping = BlockMapping::new(program.into_simplified()?, block_shape, BoundaryPolicy::InBounds)?;

    // Complete tiles need no masks, whatever the padding of the loads is.
    let call = definition.operation();
    let shape = call.parameters()[index].r#type().static_shape().unwrap();
    let is_masked = tiles.iter().any(|tile| tile.window.boundary_policy() == BoundaryPolicy::Masked)
        && !mapping.has_complete_tiles(call.grid(), shape.dimensions());
    let mapping = if is_masked { mapping.with_boundary_policy(BoundaryPolicy::Masked) } else { mapping };

    let loads = tiles.into_iter().zip(offsets).map(|(tile, offsets)| {
        let mut transforms = tile.transforms;
        let extents = tile.window.block_shape();
        if extents != mapping.block_shape() {
            let axes = offsets.iter().zip(extents).map(|(&offset, &extent)| ArraySliceAxis::new(offset, extent, 1));
            transforms.insert(0, ArrayReferenceTransform::Slice { axes: axes.collect() });
        }
        (tile.output, transforms)
    });
    let loads = loads.collect();

    Ok(TileWindow { mapping, loads })
}

/// Returns the axes of the window that the tile indexes. Batching may remove singleton axes before the load.
/// Every other axis must span the full array, or masking against the array could expose elements outside the view.
fn tile_axes(parameter: &KernelParameter, load: &TileLoadOperation) -> Result<Vec<usize>, &'static str> {
    let mapping = parameter.mapping();
    let block_shape = mapping.block_shape();
    let mut axes = (0..block_shape.len()).collect::<Vec<_>>();
    for transform in load.transforms() {
        match transform {
            ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) }
                if block_shape[axes[*axis]] == 1 =>
            {
                axes.remove(*axis);
            }
            _ => return Err("the body loads tiles from a part of a window"),
        }
    }

    let shape = parameter.r#type().static_shape().unwrap();
    let is_whole = axes.iter().all(|&axis| block_shape[axis] == shape.dimensions()[axis]);
    if !is_whole || mapping.boundary_policy() == BoundaryPolicy::Masked {
        return Err("the body loads tiles from a window that is not the whole array");
    }

    Ok(axes)
}

/// Returns the window of the array of the parameter at `index` that `load` reads. For example, a load at `[i]` from
/// `x.tiles([2])` reads the window with the start `2 * i` and the shape `[2]` if `x` is the whole array. Returns
/// [`None`] for a start that depends on more than the grid coordinates (e.g., one read from a table).
///
/// # Parameters
///
///   - `load`: Tile load in the entry region of `definition`.
///   - `inputs`: Inputs of `load`.
fn load_window<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    index: usize,
    load: &TileLoadOperation,
    inputs: &[AtomId],
) -> Result<Option<BlockMapping>, KernelTransformError> {
    let unsupported = |message: &str| KernelTransformError::Unsupported { message: message.to_owned() };
    let call = definition.operation();
    let mapping = call.parameters()[index].mapping();
    let axes = tile_axes(&call.parameters()[index], load).map_err(unsupported)?;
    let mut block_shape = mapping.block_shape().to_vec();

    // Mapping programs contain only dimension arithmetic, so copy the part of it that depends on the grid coordinates.
    let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
    let coordinate_types = call.coordinate_types().iter();
    let coordinates = coordinate_types.map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
    let entry = definition.body().entry_region();
    let body_coordinates = entry.input_ids()[call.parameters().len()..].iter().copied();
    let mut atoms = body_coordinates.zip(coordinates.iter().copied()).collect::<BTreeMap<_, _>>();
    for (position, atom) in entry.atoms().iter().enumerate() {
        if let Atom::Constant(value @ ArrayIrValue::Dimension(_)) = atom {
            atoms.insert(AtomId::new(position), builder.add_constant(value.clone()));
        }
    }

    for instruction in entry.instructions() {
        let inputs = instruction.inputs().iter().map(|input| atoms.get(input).copied()).collect::<Option<Vec<_>>>();
        if let KernelOperation::Portable(operation @ ArrayIrOperation::Dimension(_)) = instruction.operation()
            && let Some(inputs) = inputs
        {
            let outputs =
                builder.add_instruction(operation.clone(), vec![], inputs, None).map_err(KernelError::from)?;
            atoms.extend(instruction.outputs().iter().copied().zip(outputs.iter().copied()));
        }
    }

    let mut starts = builder.splice_program(mapping.program(), &coordinates).map_err(KernelError::from)?.to_vec();
    for ((&axis, &extent), start) in axes.iter().zip(load.block_shape()).zip(&inputs[1..]) {
        block_shape[axis] = extent;
        let Some(&position) = atoms.get(start) else { return Ok(None) };
        starts[axis] = position;
    }

    let (input_count, output_count) = (coordinates.len(), starts.len());
    let program = builder
        .build(starts, vec![Placeholder; input_count], vec![Placeholder; output_count])
        .and_then(|program| program.into_simplified())
        .map_err(KernelError::from)?;

    Ok(Some(BlockMapping::new(program, block_shape, load.boundary_policy()).map_err(KernelError::from)?))
}

/// Returns the body of `definition` with every load in `tiles` and every masked load and store expressed as a read, a
/// write and selections. The result takes the inputs of the body of `call`. A read of a window that is partly outside
/// of its array stands for a block with zeros there, except that the contents of an output window are unspecified
/// there. A load that replaces these elements needs the validity of the window, which the result obtains with a
/// [`WindowMaskOperation`] in the entry region. Such a load remains unchanged in other regions.
///
/// # Parameters
///
///   - `definition`: Kernel that provides the body.
///   - `call`: Call of `definition` with a parameter for each window of a differentiated input.
///   - `sources`: Position among the parameters of `definition` for each parameter of `call`.
///   - `tiles`: Position among the parameters of `call` of the window that holds the tile of each load, along with the
///     transforms that select the tile. Outputs in the entry region identify the loads.
fn unmasked_body<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    call: &KernelCallOperation,
    sources: &[usize],
    tiles: &BTreeMap<AtomId, (usize, Vec<ArrayReferenceTransform>)>,
) -> Result<ValueProgram<KernelOperation<Extension>>, ProgramError> {
    // The first window of each parameter takes its place among the inputs. The other windows are additional inputs,
    // which move to their final positions afterwards. References to windows with tiles have new types, but only the
    // replaced tile loads use them.
    let body = definition.body().entry_region_ref();
    let mut additional_inputs = body.input_ids().len()..;
    let mut positions = Vec::with_capacity(call.body_input_types().len());

    for (window, source) in sources.iter().enumerate() {
        let is_first = !sources[..window].contains(source);
        positions.push(if is_first { *source } else { additional_inputs.next().unwrap() });
    }
    positions.extend(definition.operation().parameters().len()..body.input_ids().len());

    let mut input_types = positions.iter().zip(call.body_input_types()).collect::<Vec<_>>();
    input_types.sort_by_key(|(position, _)| **position);
    let input_types = input_types.into_iter().map(|(_, r#type)| r#type).collect();

    let body = rewrite_region(body, input_types, &mut |builder, region, instruction, inputs| {
        let parameters = match instruction.operation() {
            KernelOperation::TileLoad(_) | KernelOperation::MaskedLoad(_) | KernelOperation::MaskedStore(_) => {
                referenced_parameters(definition, ValueId::new(region, instruction.inputs()[0]))
            }
            _ => return Ok(None),
        };

        let mut parameters =
            parameters.into_iter().map(|index| &definition.operation().parameters()[index]).collect::<Vec<_>>();

        let (reference, transforms, mask, other, bindings) = match instruction.operation() {
            KernelOperation::TileLoad(load) if region == body.id() => {
                let Some((window, transforms)) = tiles.get(&instruction.outputs()[0]) else { return Ok(None) };
                let (inputs, bindings) = inputs.split_at(2 + load.block_shape().len());
                parameters = vec![&call.parameters()[*window]];
                let reference = builder.input_ids()[positions[*window]];
                (reference, &transforms[..], None, inputs[inputs.len() - 1], bindings)
            }
            KernelOperation::MaskedLoad(load) => {
                (inputs[0], load.transforms(), Some(inputs[1]), inputs[2], &inputs[3..])
            }
            KernelOperation::MaskedStore(store) => {
                let (mut value, mask) = (inputs[1], inputs[2]);
                if !is_filled_with(builder, mask, 1) {
                    let read = ReferenceReadOperation::new().with_transforms(store.transforms().to_vec());
                    let previous = stage(builder, instruction, read, [&inputs[..1], &inputs[3..]].concat())?;
                    let select = ArrayOperation::Select(SelectOperation::new());
                    value = stage(builder, instruction, select, vec![mask, value, previous])?;
                }
                let write = ReferenceWriteOperation::new().with_transforms(store.transforms().to_vec());
                let inputs = [&[inputs[0], value], &inputs[3..]].concat();
                builder.add_instruction(write, vec![], inputs, Some(instruction.provenance().clone()))?;
                return Ok(Some(vec![]));
            }
            _ => return Ok(None),
        };

        let is_partial =
            parameters.iter().any(|parameter| parameter.mapping().boundary_policy() == BoundaryPolicy::Masked);
        let is_output = parameters.iter().any(|parameter| parameter.access() != KernelParameterAccess::ReadOnly);
        let needs_validity = is_partial && (is_output || !is_filled_with(builder, other, 0));
        if needs_validity && region != body.id() {
            return Ok(None);
        }

        let view = [&[reference], bindings].concat();
        let read = ReferenceReadOperation::new().with_transforms(transforms.to_vec());
        let value = stage(builder, instruction, read, view.clone())?;
        let mut condition = mask.filter(|&mask| !is_filled_with(builder, mask, 1));
        if needs_validity {
            let validity = WindowMaskOperation::new().with_transforms(transforms.to_vec());
            let validity = stage(builder, instruction, KernelOperation::WindowMask(validity), view)?;
            let and = ArrayOperation::And(AndOperation::new());
            condition = Some(match condition {
                Some(mask) => stage(builder, instruction, and, vec![mask, validity])?,
                None => validity,
            });
        }
        let Some(condition) = condition else { return Ok(Some(vec![value])) };

        // The padding of a tile is a scalar.
        let mut other = other;
        let types = [value, other].map(|atom| builder.atoms()[atom.index()].r#type().into_owned());
        if let [ArrayIrType::Array(value), ArrayIrType::Array(padding)] = types
            && value.rank() != padding.rank()
        {
            let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(value, vec![]));
            other = stage(builder, instruction, broadcast, vec![other])?;
        }

        let select = ArrayOperation::Select(SelectOperation::new());

        Ok(Some(vec![stage(builder, instruction, select, vec![condition, value, other])?]))
    })?;

    body.with_boundary(&positions, &[])
}

/// Replaces table lookups and tile loads left in a loop after [`split_loads`] has moved independent work out.
/// Both primal and tangent computations need the slices, including those of tables and inputs without tangents.
fn sliced_tile_loads<Extension: KernelExtension>(
    body: ValueProgram<KernelOperation<Extension>>,
    call: &KernelCallOperation,
    sources: &[usize],
    is_known: &[bool],
    tile_accesses: &mut BTreeMap<usize, TileLoadOperation>,
) -> Result<ValueProgram<KernelOperation<Extension>>, ProgramError> {
    /// Source of the padding value shared by all tile loads from the same loop input.
    enum Padding {
        /// Scalar constant copied from the loop body to pad the input before the loop.
        Constant(Array),

        /// Atom in the enclosing region for a known input that the loop carries unchanged.
        Invariant(AtomId),
    }

    let entry = body.entry_region_ref();
    let is_tile = |step: &Instruction<_>| matches!(step.operation(), KernelOperation::TileLoad(_));
    if !entry.instructions_in_closure().any(|(_, step)| is_tile(step)) {
        return Ok(body);
    }

    // A user read of the same array followed by a pad could otherwise be mistaken for the conversion below.
    // Check the remaining program only. The separate loads still have their own references.
    let analysis = entry.reference_analysis(0)?;
    let mut other = BTreeSet::new();
    for (id, step) in entry.instructions_in_closure() {
        if !step.regions().is_empty() {
            continue;
        }

        let region = entry.with_id(id.region())?;
        for &input in step.inputs() {
            if !region.atoms()[input.index()].r#type().is_reference() {
                continue;
            }

            let reference = ValueId::new(id.region(), input);
            for window in referenced_inputs(&analysis, entry.id(), reference) {
                let KernelOperation::TileLoad(load) = step.operation() else {
                    other.insert(window);
                    continue;
                };

                if id.region() != entry.id()
                    && !entry.instructions().iter().any(|parent| {
                        matches!(parent.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                            && parent.regions()[1] == id.region()
                    })
                {
                    let input = input_index(call, sources, window);
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "a condition or a nested loop loads a tile of input {input}, so move the load into the \
                             outer loop body",
                        ),
                    });
                }

                if tile_accesses.entry(window).or_insert_with(|| load.clone()) != load {
                    let input = input_index(call, sources, window);
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "use one tile shape, view and boundary policy for dynamic tiles of input {input}"
                        ),
                    });
                }
            }
        }
    }

    if let Some(&window) = tile_accesses.keys().find(|window| other.contains(*window)) {
        let input = input_index(call, sources, window);
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "the body loads dynamic tiles of input {input} and also accesses it in another way, \
                 so use separate inputs",
            ),
        });
    }

    let window_of = |builder: &KernelBuilder<Extension>, reference| {
        let window = builder.input_ids().iter().position(|&input| input == reference);
        window
            .filter(|&window| tile_accesses.contains_key(&window))
            .ok_or_else(|| ProgramError::UnsupportedOperation {
                message: "load tiles directly from a read-only kernel input".to_owned(),
            })
    };

    let unsupported = |window, kind: &str, reason: &str| ProgramError::UnsupportedOperation {
        message: format!(
            "cannot represent {kind} tiles of input {} as slices because {reason}",
            input_index(call, sources, window),
        ),
    };

    let padded = |builder: &mut KernelBuilder<Extension>,
                  step: &Instruction<KernelOperation<Extension>>,
                  window: usize,
                  reference,
                  other,
                  kind: &str| {
        let parameter = &call.parameters()[window];
        let load = &tile_accesses[&window];
        let shape = load.block_shape();
        if parameter.access() != KernelParameterAccess::ReadOnly {
            return Err(ProgramError::UnsupportedOperation {
                message: "load tiles from a separate read-only input".to_owned(),
            });
        }

        let axes = tile_axes(parameter, load)
            .map_err(|reason| unsupported(window, kind, &format!("{reason}, so load from the whole array")))?;

        // The read disappears during reference discharge. Only singleton batch axes may be removed before padding,
        // so reshaping gives exactly the accessed view and preserves the order of its elements.
        let window_shape = parameter.mapping().block_shape();
        if axes.iter().zip(shape).any(|(&axis, &extent)| window_shape[axis] > MAX_DIMENSION_EXTENT - extent) {
            return Err(unsupported(window, kind, "padding would exceed the largest representable dimension"));
        }

        let mut value = stage(builder, step, ReferenceReadOperation::new(), vec![reference])?;
        if !load.transforms().is_empty() {
            let view = axes.iter().map(|&axis| window_shape[axis]).collect::<Vec<_>>();
            let reshape = ArrayOperation::Reshape(ReshapeOperation::new(window_shape, view));
            value = stage(builder, step, reshape, vec![value])?;
        }

        let high = shape.iter().map(|&extent| i64::try_from(extent).unwrap()).collect();
        let pad = PadOperation::new(vec![0; shape.len()], high, vec![0; shape.len()])?;
        stage(builder, step, ArrayOperation::Pad(pad), vec![value, other])
    };

    rewrite_region(entry, entry.input_types(), &mut |builder, region, instruction, inputs| {
        if region != entry.id() {
            return Ok(None);
        }

        if let KernelOperation::TileLoad(load) = instruction.operation() {
            // Each lookup keeps its own fill, starts and provenance. A check on an independent index has already moved
            // into the separate loads, but a check on the tile itself cannot be dropped.
            let window = window_of(builder, inputs[0])?;
            let other = 1 + load.block_shape().len();
            if load.requires_runtime_assertion() {
                return Err(unsupported(window, "table", "the tile requires a bounds check, so prove its bounds"));
            }

            if !is_known[instruction.inputs()[other].index()] {
                return Err(unsupported(window, "table", "the padding may have a tangent, so use constant padding"));
            }

            let value = padded(builder, instruction, window, inputs[0], inputs[other], "table")?;
            let tile = slice_tile(builder, instruction, load, value, &inputs[1..other])?;
            return Ok(Some(vec![tile]));
        }

        if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
            return Ok(None);
        }

        let condition = entry.with_id(instruction.regions()[0])?;
        let iteration = entry.with_id(instruction.regions()[1])?;
        if !iteration.instructions().iter().any(is_tile) {
            return Ok(None);
        }

        // A pullback may split or replay the loop. Even a check on an inactive table must run exactly once per original
        // iteration, and never when the condition initially fails.
        for (_, step) in condition.instructions_in_closure().chain(iteration.instructions_in_closure()) {
            if step.operation().effects().declares(EffectClass::OrderedAssertion) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "kernel pushforwards and transposes cannot split a loop with an ordered assertion in `{}`, \
                         so use indices with proven bounds",
                        step.operation().name(),
                    ),
                });
            }
        }

        let mut padding = BTreeMap::new();
        let mut states = inputs.to_vec();
        for step in iteration.instructions() {
            let KernelOperation::TileLoad(load) = step.operation() else { continue };
            let source = step.inputs()[0];
            let slot = iteration.input_ids().iter().position(|&input| input == source);
            let slot = slot.filter(|&slot| iteration.output_ids()[slot] == source).ok_or_else(|| {
                ProgramError::UnsupportedOperation {
                    message: "load tiles directly from a read-only input carried unchanged through the loop".to_owned(),
                }
            })?;

            let window = window_of(builder, inputs[slot])?;

            // A loop-invariant scalar can move to the pad if it is constant for this derivative. Its original value
            // is needed even for a source that has no tangent.
            let shape = load.block_shape();
            let other = step.inputs()[1 + shape.len()];
            let fill = if let Some(value) = constant_array(iteration.atoms(), iteration.instructions(), other)? {
                Padding::Constant(value)
            } else if let Some(index) = iteration.input_ids().iter().position(|&input| input == other)
                && iteration.output_ids()[index] == other
                && is_known[instruction.inputs()[index].index()]
            {
                Padding::Invariant(inputs[index])
            } else {
                return Err(unsupported(
                    window,
                    "loop",
                    "the padding may change or have a tangent, so use constant padding",
                ));
            };

            if let Some(previous) = padding.get(&slot) {
                // Array equality identifies signed zeros and distinguishes identical NaNs. A tile load preserves their
                // exact encodings.
                let same = match (previous, &fill) {
                    (Padding::Constant(left), Padding::Constant(right)) => {
                        left.r#type() == right.r#type() && left.logical_bytes() == right.logical_bytes()
                    }
                    (Padding::Invariant(left), Padding::Invariant(right)) => left == right,
                    _ => false,
                };
                if !same {
                    return Err(unsupported(
                        window,
                        "loop",
                        "the loads have different padding, so use one fill per loop input",
                    ));
                }

                continue;
            }

            let other = match &fill {
                Padding::Constant(value) => builder.add_constant(ArrayIrValue::Array(value.clone())),
                Padding::Invariant(input) => *input,
            };

            padding.insert(slot, fill);

            states[slot] = padded(builder, step, window, inputs[slot], other, "loop")?;
        }

        let mut regions = Vec::new();
        for source in [condition, iteration] {
            let mut types = source.input_types();
            for &slot in padding.keys() {
                types[slot] = builder.atoms()[states[slot].index()].r#type().into_owned();
            }

            let program = rewrite_region(source, types, &mut |builder, region, step, inputs| {
                let KernelOperation::TileLoad(load) = step.operation() else { return Ok(None) };
                if region != iteration.id() {
                    return Err(ProgramError::UnsupportedOperation {
                        message: "move tile loads out of conditions and nested loops into the outer loop body"
                            .to_owned(),
                    });
                }

                let tile = slice_tile(builder, step, load, inputs[0], &inputs[1..1 + load.block_shape().len()])?;
                Ok(Some(vec![tile]))
            })?;

            regions.push(builder.import_program(program));
        }

        // Outside the loop, later accesses still use the original reference.
        let mut outputs = builder
            .add_instruction(instruction.operation().clone(), regions, states, Some(instruction.provenance().clone()))?
            .to_vec();
        for &slot in padding.keys() {
            outputs[slot] = inputs[slot];
        }
        Ok(Some(outputs))
    })
}

/// Keeps the original element starts as lossless scalar inputs to a homogeneous dynamic slice. Its transpose produces
/// an update at the same starts, from which the derived kernel recovers a tile addition.
fn slice_tile<Extension: KernelExtension>(
    builder: &mut KernelBuilder<Extension>,
    step: &Instruction<KernelOperation<Extension>>,
    load: &TileLoadOperation,
    value: AtomId,
    starts: &[AtomId],
) -> Result<AtomId, ProgramError> {
    let mut inputs = vec![value];
    for &start in starts {
        inputs.push(stage(builder, step, DimensionToScalarOperation, vec![start])?);
    }
    let slice = ArrayOperation::DynamicSlice(DynamicSliceOperation::new(load.block_shape().to_vec()));
    stage(builder, step, slice, inputs)
}

/// Splits `body` into a program with the loads that array IR does not support and the rest, which takes their results
/// as additional inputs. Such a load can move if everything that it depends on is constant for the derivative. The
/// loads take the same inputs as `body`. An operation outside of array IR that cannot move causes an error that names
/// it.
fn split_loads<Extension: KernelExtension>(
    body: &ValueProgram<KernelOperation<Extension>>,
    call: &KernelCallOperation,
    sources: &[usize],
    selected: &[usize],
    tile_accesses: &mut BTreeMap<usize, TileLoadOperation>,
) -> Result<(ValueProgram<KernelOperation<Extension>>, PortableProgram), ProgramError> {
    let entry = body.entry_region();
    let (references, coordinates) = entry.input_ids().split_at(call.parameters().len());
    let mut is_known = entry.atoms().iter().map(Atom::is_constant).collect::<Vec<_>>();
    let constant_inputs = parameter_positions(call).0.into_iter().filter(|index| !selected.contains(index));
    let constant_inputs = constant_inputs.map(|index| &references[index]);
    constant_inputs.chain(coordinates).for_each(|input| is_known[input.index()] = true);

    // A loop returns the references in its state, which are the ones that it takes. If the loop moves, then the rest of
    // the body uses those instead.
    let mut origins = (0..entry.atoms().len()).map(AtomId::new).collect::<Vec<_>>();
    let mut known_instructions = Vec::new();
    let mut instructions = Vec::new();
    let mut loaded = Vec::new();
    for instruction in entry.instructions() {
        let (operation, mut inputs, outputs, regions, provenance) = instruction.clone().into_parts();
        inputs.iter_mut().for_each(|input| *input = origins[input.index()]);
        let instruction = Instruction::new(operation, inputs, outputs, regions).with_provenance(provenance);

        // A window mask depends only on the window and not on the contents of the array.
        let mut inputs = instruction.inputs();
        if matches!(instruction.operation(), KernelOperation::WindowMask(_)) && references.contains(&inputs[0]) {
            inputs = &inputs[1..];
        }
        let is_reference = |atom: &AtomId| entry.atoms()[atom.index()].r#type().is_reference();
        let origin = |output| instruction.operation().reference_output_identity_input(output);
        let mut outputs = instruction.outputs().iter().enumerate();
        let can_move = inputs.iter().all(|input| is_known[input.index()])
            && outputs.all(|(index, output)| !is_reference(output) || origin(index).is_some());

        // Runtime checks (e.g., of an index that comes from the contents of an array) must run only once, so they
        // move too.
        let is_pure = |operation: &KernelOperation<Extension>| {
            matches!(operation, KernelOperation::Portable(_))
                && !operation.effects().declares(EffectClass::OrderedAssertion)
        };

        let needs_move = !is_pure(instruction.operation())
            || instruction.regions().iter().any(|&region| {
                let region = body.region_ref(region).unwrap();
                region.instructions_in_closure().any(|(_, instruction)| !is_pure(instruction.operation()))
            });

        if can_move {
            instruction.outputs().iter().for_each(|output| is_known[output.index()] = true);
            known_instructions.push(instruction.clone());
        }

        if can_move && needs_move {
            for (index, output) in instruction.outputs().iter().enumerate() {
                match origin(index) {
                    Some(input) if is_reference(output) => origins[output.index()] = instruction.inputs()[input],
                    _ => loaded.push(*output),
                }
            }
        } else {
            instructions.push(instruction);
        }
    }

    let loads = Region::new(entry.atoms().to_vec(), entry.input_ids().to_vec(), loaded.clone(), known_instructions);
    let values = Region::new(entry.atoms().to_vec(), [entry.input_ids(), &loaded].concat(), vec![], instructions);
    let loads = without_unused_loads(with_entry_region(body, loads)?)?;
    let values = with_entry_region(body, values)?;
    let values = sliced_tile_loads(values, call, sources, &is_known, tile_accesses)?.into_simplified()?;

    let mut remaining = values.entry_region_ref().instructions_in_closure();
    if let Some((id, instruction)) =
        remaining.find(|(_, instruction)| !matches!(instruction.operation(), KernelOperation::Portable(_)))
    {
        let location = if id.region() == values.entry() {
            ""
        } else {
            " in a loop or a condition that uses a differentiated input or an output (`#[unroll]` avoids a loop)"
        };
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "kernel pushforwards and transposes do not support `{}`{location}",
                instruction.operation().name(),
            ),
        });
    }

    let values = values.map_operations(|operation| match operation {
        KernelOperation::Portable(operation) => Ok(operation.clone()),
        _ => unreachable!("the remaining operations are in array IR"),
    })?;

    Ok((loads, values))
}

/// Returns the position of the output of `region` that is the sum of `contents` and a value that does not depend
/// on them, or [`None`] if there is no such output or if anything else in `region` may depend on `contents`. The
/// `contents` are those of an output window when any step but the first one of a carry axis starts. Elements outside
/// of the array do not matter because a kernel never publishes them.
///
/// Besides additions, conditions and subtractions from the contents, this accepts operations that come from masked
/// loads and from reads and writes of views. A sum over a part of the window must replace the elements that it was
/// read from.
///
/// # Parameters
///
///   - `region`: Region that contains all uses of `contents`.
///   - `contents`: Input of `region`.
///   - `window_masks`: Inputs of `region` that hold a mask of the output, along with the part of the window that each
///     of them belongs to.
fn accumulated_output(
    region: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>,
    contents: AtomId,
    window_masks: &BTreeMap<AtomId, Vec<ArraySliceAxis>>,
) -> Result<Option<usize>, ProgramError> {
    let r#type = |atom: AtomId| region.atoms()[atom.index()].r#type();
    let extents = |atom: AtomId| match &*r#type(atom) {
        ArrayIrType::Array(r#type) => r#type.static_shape().map(|shape| shape.dimensions().to_vec()),
        _ => None,
    };
    let Some(window_extents) = extents(contents) else { return Ok(None) };
    let window = window_extents.iter().map(|&extent| ArraySliceAxis::new(0, extent, 1)).collect::<Vec<_>>();

    // Returns the part of the window that a slice of `atom` selects, where `atom` holds the elements of `part`. Views
    // can add or remove axes of extent 1.
    let sliced_part = |part: &[ArraySliceAxis], atom: AtomId, starts: &[usize], slice: AtomId| {
        let (extents, slice_extents) = (extents(atom)?, extents(slice)?);
        let mut axes = (0..extents.len()).filter(|&axis| extents[axis] != 1);
        let part = part.iter().map(|axis| match axis.size() {
            1 => Some(*axis),
            size => {
                let position = axes.next().filter(|&position| extents[position] == size)?;
                Some(ArraySliceAxis::new(axis.start() + starts[position], slice_extents[position], 1))
            }
        });
        let part = part.collect::<Option<Vec<_>>>()?;
        axes.next().is_none().then_some(part)
    };

    // Each of these atoms is the sum of the contents and a value that does not depend on them, for a part of the
    // window. An instruction can use them only to compute another such sum.
    let mut sums = BTreeMap::from([(contents, window.clone())]);
    for instruction in region.instructions() {
        let inputs = instruction.inputs();
        let uses = (0..inputs.len()).filter(|&input| sums.contains_key(&inputs[input])).collect::<Vec<_>>();
        let part = |input: usize| &sums[&inputs[input]];

        let (output, part) = match (instruction.operation(), &uses[..]) {
            (_, []) => continue,
            (ArrayIrOperation::Array(ArrayOperation::Add(_) | ArrayOperation::Reshape(_)), &[input]) => {
                (0, part(input).clone())
            }
            (ArrayIrOperation::Array(ArrayOperation::Sub(_)), [0]) => (0, part(0).clone()),
            (ArrayIrOperation::Array(ArrayOperation::Slice(slice)), [0])
                if slice.strides().iter().all(|&stride| stride == 1)
                    && let Some(part) =
                        sliced_part(part(0), inputs[0], slice.start_indices(), instruction.outputs()[0]) =>
            {
                (0, part)
            }
            (ArrayIrOperation::Array(ArrayOperation::UpdateSlice(update)), [0, 1])
                if sliced_part(part(0), inputs[0], update.start_indices(), inputs[1]).as_ref() == Some(part(1)) =>
            {
                (0, part(0).clone())
            }
            (ArrayIrOperation::Array(ArrayOperation::UpdateSlice(_)), uses)
                if extents(inputs[0]) == extents(inputs[1]) =>
            {
                // An update of a whole array replaces all of its elements.
                if uses == [0] {
                    continue;
                }
                (0, part(1).clone())
            }
            (ArrayIrOperation::Array(ArrayOperation::Select(_)), uses)
                if window_masks.get(&inputs[0]) == Some(part(uses[0])) =>
            {
                // The window mask of a part selects all of its elements that matter.
                if uses == [2] {
                    continue;
                }
                (0, part(1).clone())
            }
            (ArrayIrOperation::Condition(_), &[position]) if position > 0 => {
                // Later steps can take any branch of a condition that partial evaluation does not decide.
                let mut outputs = BTreeSet::new();
                for &branch in instruction.regions() {
                    let branch = region.with_id(branch)?;
                    outputs.insert(accumulated_output(branch, branch.input_ids()[position - 1], &BTreeMap::new())?);
                }

                let (Some(Some(output)), 1) = (outputs.first(), outputs.len()) else { return Ok(None) };
                (*output, part(position).clone())
            }
            _ => return Ok(None),
        };

        sums.insert(instruction.outputs()[output], part);
    }

    let outputs = region.output_ids().iter().enumerate();
    let mut outputs = outputs.filter_map(|(position, output)| Some((position, sums.get(output)?)));
    match (outputs.next(), outputs.next()) {
        (Some((position, part)), None) if *part == window => Ok(Some(position)),
        _ => Ok(None),
    }
}

/// Loads the tile that `mapping` selects at the grid point with the given `coordinates` from the `reference` of
/// `parameter`. Elements outside of the array are zeros.
fn load_tile<Extension: KernelExtension>(
    builder: &mut KernelBuilder<Extension>,
    reference: AtomId,
    mapping: &BlockMapping,
    coordinates: &[AtomId],
    parameter: &KernelParameter,
) -> Result<AtomId, ProgramError> {
    let starts = mapping.program().map_operations(|operation| Ok(KernelOperation::Portable(operation.clone())))?;
    let mut starts = builder.splice_program(&starts, coordinates)?.to_vec();

    // A loop and an entry load of the same input share its batch selection. The mapping has already selected these
    // singleton axes, so applying their global starts again would read outside the window. Remove them in descending
    // order and restore their dimensions on the tile that the value program consumes.
    let full_shape = parameter.r#type().static_shape().unwrap();
    let mut shape = mapping.block_shape().to_vec();
    let mut transforms = Vec::new();
    for axis in (0..shape.len()).rev() {
        if parameter.mapping().block_shape()[axis] != full_shape.dimensions()[axis] {
            transforms.push(ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) });
            starts.remove(axis);
            shape.remove(axis);
        }
    }

    let zero = ArrayOperation::Zero(ZeroOperation::new(parameter.referent_type().scalar_like()?));
    let zero = builder.add_instruction(zero, vec![], vec![], None)?[0];
    let inputs = [&[reference], &starts[..], &[zero]].concat();
    let input_types = inputs.iter().map(|input| builder.atoms()[input.index()].r#type().into_owned());
    let input_types = input_types.collect::<Vec<_>>();
    let load = TileLoadOperation::new(shape.clone(), mapping.boundary_policy())?.with_transforms(transforms);
    let tile = builder.add_instruction(load.with_input_types(&input_types)?, vec![], inputs, None)?[0];
    if shape == mapping.block_shape() {
        return Ok(tile);
    }
    let reshape = ArrayOperation::Reshape(ReshapeOperation::new(shape, mapping.block_shape()));

    Ok(builder.add_instruction(reshape, vec![], vec![tile], None)?[0])
}

/// Returns the terms whose sum is `output`, in the order in which `region` computes them. A sum has the terms of both
/// sides, and an update of zeros has the terms of the update. The kernel stores each term to the part of the window
/// that it fills. Terms that all fill the whole window remain a single block.
///
/// # Parameters
///
///   - `region`: Entry region of a program over values.
///   - `output`: Output of `region`.
///   - `parameter`: Parameter to which the kernel stores the output.
///   - `leading_axes`: Transforms that remove the additional leading axes of `parameter`.
///   - `has_contents`: Whether the kernel adds the output to the contents of the window.
fn output_blocks<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    output: AtomId,
    parameter: &KernelParameter,
    leading_axes: &[ArrayReferenceTransform],
    has_contents: bool,
) -> Result<Vec<OutputBlock>, ProgramError> {
    let instructions = region.instructions();
    let producers = region.region().instruction_by_output();
    let mut use_counts = vec![0; region.atoms().len()];
    let inputs = instructions.iter().flat_map(|instruction| instruction.inputs());
    inputs.for_each(|input| use_counts[input.index()] += 1);
    region.output_ids().iter().for_each(|output| use_counts[output.index()] += 1);

    let shape = |atom: AtomId| match &*region.atoms()[atom.index()].r#type() {
        ArrayIrType::Array(r#type) => r#type.static_shape(),
        _ => None,
    };

    // Each of these values is the sum of others that fill only a part of it. A value with another use is needed as a
    // whole anyway.
    let mut zeros = BTreeSet::new();
    let mut sums = BTreeMap::new();
    for instruction in instructions {
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else { continue };
        let (inputs, &[output]) = (instruction.inputs(), instruction.outputs()) else { continue };
        if matches!(operation, ArrayOperation::Zero(_)) {
            zeros.insert(output);
        }
        if use_counts[output.index()] != 1 {
            continue;
        }

        let mut path = ArrayReferenceTransformPath::root();
        let terms = match operation {
            ArrayOperation::Add(_) | ArrayOperation::Reshape(_)
                if inputs.iter().any(|input| sums.contains_key(input)) =>
            {
                inputs
            }
            ArrayOperation::UpdateSlice(update)
                if zeros.contains(&inputs[0])
                    && let Some(extents) = shape(inputs[1]) =>
            {
                let axes = update.start_indices().iter().zip(extents.dimensions());
                let axes = axes.map(|(&start, &extent)| ArraySliceAxis::new(start, extent, 1)).collect();
                path.push_transform(ArrayReferenceTransform::Slice { axes });
                &inputs[1..2]
            }
            ArrayOperation::DynamicUpdateSlice(update)
                if zeros.contains(&inputs[0])
                    && update.allows_negative_indices()
                    && let (Some(extents), Some(update_extents)) = (shape(inputs[0]), shape(inputs[1])) =>
            {
                // References support dynamic indices but no dynamic slices.
                let (extents, update_extents) = (extents.dimensions(), update_extents.dimensions());
                let axes = (0..extents.len()).rev().filter(|&axis| extents[axis] != update_extents[axis]);
                if axes.clone().any(|axis| update_extents[axis] != 1) {
                    continue;
                }
                for axis in axes {
                    let index = ArrayReferenceTransformIndex::Dynamic;
                    let binding = ValueId::new(region.id(), inputs[2 + axis]);
                    path.push_bound_transform(ArrayReferenceTransform::Index { axis, index }, vec![binding]);
                }
                &inputs[1..2]
            }
            _ => continue,
        };

        sums.insert(output, (terms, path));
    }

    let window_type = parameter.referent_type();
    let mut blocks = Vec::new();
    let mut terms = vec![(output, ArrayReferenceTransformPath::from_transforms(leading_axes, &[])?)];
    while let Some((value, mut path)) = terms.pop() {
        if let Some((values, suffix)) = sums.get(&value) {
            // A reshape can remove axes of extent 1 (e.g., that of a selected row), so remove them from the part too.
            let extents = shape(value).unwrap().dimensions().to_vec();
            let mut part = path.output_type(window_type)?.static_shape().unwrap().dimensions().to_vec();
            while part.len() > extents.len()
                && let Some(axis) = (0..part.len()).find(|&axis| part[axis] == 1 && extents.get(axis) != Some(&1))
            {
                let index = ArrayReferenceTransformIndex::Static(0);
                path.push_transform(ArrayReferenceTransform::Index { axis, index });
                part.remove(axis);
            }

            // A value for a dynamic index still has the axis that the index removes until a reshape removes it.
            let is_reshape = values.len() == 1 && suffix.transforms().next().is_none();
            if is_reshape || part == extents {
                path.append(suffix.clone());
                terms.extend(values.iter().rev().map(|&value| (value, path.clone())));
                continue;
            }
        }

        let indices = path.bound_transforms().iter().flat_map(|transform| transform.bindings());
        let atoms = indices.map(|index| index.atom()).chain([value]);
        let position = atoms.filter_map(|atom| producers[atom.index()]).max().map_or(0, |position| position + 1);
        blocks.push(OutputBlock { value, path, position, needs_zeros: false, is_added: has_contents });
    }

    // When an output has several blocks, storing each as soon as it is known can keep fewer blocks live at once. The
    // caller then also moves the loads. For a single block, some compilers benefit from delaying the store.
    blocks.sort_by_key(|block| block.position);
    if let [block] = &mut blocks[..] {
        block.position = instructions.len();
    }

    // A block that shares elements with an earlier one is added to it. All of its elements must have a value before
    // that, and so must the whole window at the end.
    let root_type = parameter.body_type();
    for index in 1..blocks.len() {
        let (earlier, later) = blocks.split_at_mut(index);
        let overlap = |other: &OutputBlock| other.path.overlap(&later[0].path, &root_type);
        later[0].is_added |= earlier.iter().any(|other| overlap(other) != ReferenceViewOverlap::Disjoint);
    }

    let size = |path: &ArrayReferenceTransformPath| {
        let axes = path.root_slice_axes(window_type);
        axes.map_or(0, |axes| axes.iter().map(|axis| axis.size()).product::<usize>())
    };
    let window_size = size(&ArrayReferenceTransformPath::root());
    let is_partition = blocks.iter().all(|block| !block.is_added)
        && blocks.iter().map(|block| size(&block.path)).sum::<usize>() == window_size;
    blocks[0].needs_zeros = !has_contents && !is_partition && size(&blocks[0].path) != window_size;

    Ok(blocks)
}

/// Stores `block` to its part of the window of `reference`, which belongs to `parameter`. The `atoms` map the program
/// over values to `builder`.
fn store_block<Extension: KernelExtension>(
    builder: &mut KernelBuilder<Extension>,
    parameter: &KernelParameter,
    reference: AtomId,
    block: &OutputBlock,
    atoms: &BTreeMap<AtomId, AtomId>,
) -> Result<(), ProgramError> {
    let transforms = block.path.transforms().cloned().collect::<Vec<_>>();
    let bindings = block.path.bound_transforms().iter().flat_map(|transform| transform.bindings());
    let bindings = bindings.map(|binding| atoms[&binding.atom()]).collect::<Vec<_>>();

    let mut value = atoms[&block.value];
    let value_type = builder.atoms()[value.index()].r#type().into_owned();
    let shape = <&ArrayType>::try_from(&value_type)?.shape().clone();
    let part_type = block.path.output_type(parameter.referent_type())?;
    if shape != *part_type.shape() {
        let reshape = ArrayOperation::Reshape(ReshapeOperation::new(shape, part_type.shape().clone()));
        value = builder.add_instruction(reshape, vec![], vec![value], None)?[0];
    }

    if block.is_added {
        let read = ReferenceReadOperation::new().with_transforms(transforms.clone());
        let contents = builder.add_instruction(read, vec![], [&[reference], &bindings[..]].concat(), None)?[0];
        let add = ArrayOperation::Add(AddOperation::new());
        value = builder.add_instruction(add, vec![], vec![contents, value], None)?[0];
    }

    let write = ReferenceWriteOperation::new().with_transforms(transforms);
    builder.add_instruction(write, vec![], [&[reference, value], &bindings[..]].concat(), None)?;

    Ok(())
}

/// Stores zeros to the window of `reference`, which `transforms` select. If `step` is the coordinate of a carry axis,
/// then only the first step does this, and the later steps find the results of the steps before them there.
fn store_zeros<Extension: KernelExtension>(
    builder: &mut KernelBuilder<Extension>,
    parameter: &KernelParameter,
    reference: AtomId,
    step: Option<AtomId>,
    transforms: &[ArrayReferenceTransform],
) -> Result<(), ProgramError> {
    let window = ArrayReferenceTransformPath::<ValueId>::from_transforms(transforms, &[])?;
    let zeros = ZeroOperation::new(window.output_type(parameter.referent_type())?);
    let store = |builder: &mut KernelBuilder<Extension>, reference: AtomId| {
        let zeros = builder.add_instruction(ArrayOperation::Zero(zeros), vec![], vec![], None)?[0];
        let write = ReferenceWriteOperation::new().with_transforms(transforms.to_vec());
        builder.add_instruction(write, vec![], vec![reference, zeros], None).map(drop)
    };
    let Some(step) = step else { return store(builder, reference) };

    let mut first = KernelBuilder::new();
    let window = first.add_input(parameter.body_type());
    store(&mut first, window)?;
    let first: ValueProgram<KernelOperation<Extension>> = first.build(vec![], vec![Placeholder], vec![])?;

    let mut skip = KernelBuilder::new();
    skip.add_input(parameter.body_type());
    let skip: ValueProgram<KernelOperation<Extension>> = skip.build(vec![], vec![Placeholder], vec![])?;

    let first_step = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0)?));
    let is_first = ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal));
    let is_first = builder.add_instruction(is_first, vec![], vec![step, first_step], None)?[0];
    let regions = vec![builder.import_program(first), builder.import_program(skip)];
    let condition = ArrayIrOperation::Condition(ConditionOperation::new());
    builder.add_instruction(condition, regions, vec![is_first, reference], None)?;

    Ok(())
}

/// Replaces the reads of windows that may extend past their arrays with masked loads that give zeros there. This is the
/// inverse of the convention of [`unmasked_body`]. A read of elements that are in the array at every grid point stays
/// unmasked.
fn with_masked_reads<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
) -> Result<KernelDefinition<Extension>, KernelError> {
    let call = definition.operation();
    let extents = call.grid().static_extents().filter(|extents| !extents.contains(&0));
    let last_point = extents.map(|extents| extents.iter().map(|extent| extent - 1).collect::<Vec<_>>());

    let body = definition.body().entry_region_ref();
    let body = rewrite_region(body, body.input_types(), &mut |builder, region, instruction, inputs| {
        let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) = instruction.operation() else {
            return Ok(None);
        };
        let indices = instruction.inputs()[1..].iter().map(|&index| ValueId::new(region, index)).collect::<Vec<_>>();
        let path = ArrayReferenceTransformPath::from_transforms(read.transforms(), &indices)?;
        let is_complete = |&index: &usize| {
            let parameter = &call.parameters()[index];
            if parameter.mapping().boundary_policy() == BoundaryPolicy::InBounds {
                return true;
            }

            // The window with the greatest starts has the smallest valid part along each axis.
            let is_mutable = parameter.access() != KernelParameterAccess::ReadOnly;
            let qualification = WindowQualification::new(call.grid(), parameter, is_mutable);
            let shape = parameter.r#type().static_shape().unwrap();
            if let Some(axes) = path.root_slice_axes(parameter.referent_type())
                && let Some(point) = &last_point
                && !matches!(qualification, WindowQualification::Enumerate)
                && let Ok(window) = parameter.mapping().maximal_window(call.grid(), point, shape.dimensions())
            {
                return axes.iter().zip(window.valid_shape()).all(|(axis, valid)| axis.start() + axis.size() <= valid);
            }

            false
        };
        let reference = ValueId::new(region, instruction.inputs()[0]);
        if referenced_parameters(definition, reference).iter().all(is_complete) {
            return Ok(None);
        }

        let output = definition.body().region_ref(region)?.atoms()[instruction.outputs()[0].index()].r#type();
        let ArrayIrType::Array(r#type) = output.into_owned() else { return Ok(None) };
        let mask_type = full_mask_type(&r#type)?;
        let mask = scalar_for_type(Array::scalar(true)?, &mask_type)?;
        let mask = stage(builder, instruction, ArrayOperation::Constant(ConstantOperation::new(mask)), vec![])?;
        let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(mask_type, vec![]));
        let mask = stage(builder, instruction, broadcast, vec![mask])?;
        let zeros = stage(builder, instruction, ArrayOperation::Zero(ZeroOperation::new(r#type)), vec![])?;
        let load = MaskedLoadOperation::new().with_transforms(read.transforms().to_vec());
        let inputs = [&[inputs[0], mask, zeros], &inputs[1..]].concat();

        Ok(Some(vec![stage(builder, instruction, KernelOperation::MaskedLoad(load), inputs)?]))
    })?;

    KernelDefinition::new(definition.operation().clone(), body)
}

/// Replaces every updated slice with a concatenation of the update and the parts of the array around it, because kernel
/// compilers support no updates. For example, an update of the elements `[1, 3)` of an array `x` with five elements
/// becomes the concatenation of `x[0..1]`, the update and `x[3..5]`.
fn concatenated_updates<Extension: KernelExtension>(
    program: &ValueProgram<KernelOperation<Extension>>,
) -> Result<ValueProgram<KernelOperation<Extension>>, ProgramError> {
    let entry = program.entry_region_ref();
    rewrite_region(entry, entry.input_types(), &mut |builder, _, instruction, inputs| {
        let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::UpdateSlice(operation))) =
            instruction.operation()
        else {
            return Ok(None);
        };
        let (array, mut update) = (inputs[0], inputs[1]);
        let types = [array, update].map(|atom| builder.atoms()[atom.index()].r#type().into_owned());
        let [ArrayIrType::Array(array_type), ArrayIrType::Array(update_type)] = types else {
            return Ok(None);
        };
        let (Some(shape), Some(update_shape)) = (array_type.static_shape(), update_type.static_shape()) else {
            return Ok(None);
        };

        // Extend the update to the whole array along one axis at a time, starting with the last one. Slices of zeros
        // are zeros again, which avoids redundant slices in the compiled kernel.
        let is_zero = is_filled_with(builder, array, 0);
        let mut starts = operation.start_indices().to_vec();
        let mut limits = starts.clone();
        limits.iter_mut().zip(update_shape.dimensions()).for_each(|(limit, extent)| *limit += extent);
        for (axis, &extent) in shape.dimensions().iter().enumerate().rev() {
            let (start, limit) = (starts[axis], limits[axis]);
            let mut slice = |part_start, part_limit| {
                (starts[axis], limits[axis]) = (part_start, part_limit);
                let slice = SliceOperation::new(starts.clone(), limits.clone());
                if is_zero {
                    let slice_type = slice.infer_output_types(std::slice::from_ref(&array_type), &[])?.remove(0);
                    let zero = ArrayOperation::Zero(ZeroOperation::new(slice_type));
                    return stage(builder, instruction, zero, vec![]);
                }

                stage(builder, instruction, ArrayOperation::Slice(slice), vec![array])
            };
            let before = (start > 0).then(|| slice(0, start)).transpose()?;
            let after = (limit < extent).then(|| slice(limit, extent)).transpose()?;
            (starts[axis], limits[axis]) = (0, extent);

            let parts = before.into_iter().chain([update]).chain(after).collect::<Vec<_>>();
            if parts.len() > 1 {
                let concatenate = ConcatenateOperation::<ArrayType>::new(axis, shape.dimensions().len())?;
                update = stage(builder, instruction, ArrayOperation::Concatenate(concatenate), parts)?;
            }
        }

        Ok(Some(vec![update]))
    })
}

/// Adds an instruction with one output to `builder` in place of `source`, whose provenance it inherits, and returns
/// this output.
pub(crate) fn stage<Extension: KernelExtension, P: Into<KernelOperation<Extension>>>(
    builder: &mut KernelBuilder<Extension>,
    source: &Instruction<KernelOperation<Extension>>,
    operation: P,
    inputs: Vec<AtomId>,
) -> Result<AtomId, ProgramError> {
    Ok(builder.add_instruction(operation, vec![], inputs, Some(source.provenance().clone()))?[0])
}

/// Rebuilds `region` and the regions attached to its instructions with some of the instructions replaced. The inputs of
/// the result have the types `input_types`, which can include additional inputs after those of `region`. For each
/// instruction, `replace` takes the region that contains it, the instruction and the atoms that take the place of its
/// inputs. It either returns [`None`] to keep the instruction or stages other instructions and returns the atoms that
/// take the place of its outputs.
pub(crate) fn rewrite_region<O: Operation<Type = ArrayIrType>, F>(
    region: RegionRef<'_, ArrayIrValue<Array>, O>,
    input_types: Vec<ArrayIrType>,
    replace: &mut F,
) -> Result<ValueProgram<O>, ProgramError>
where
    F: FnMut(
        &mut ProgramBuilder<ArrayIrValue<Array>, O>,
        RegionId,
        &Instruction<O>,
        &[AtomId],
    ) -> Result<Option<Vec<AtomId>>, ProgramError>,
{
    // The two closures never run concurrently, but both add to the builder.
    let builder = RefCell::new(ProgramBuilder::new());
    let inputs = input_types.into_iter().map(|r#type| builder.borrow_mut().add_input(r#type)).collect::<Vec<_>>();
    let input_count = inputs.len();
    let outputs = region.interpret_with(
        inputs[..region.input_ids().len()].to_vec(),
        |_, constant| Ok(builder.borrow_mut().add_constant(constant.clone())),
        |instruction, inputs| {
            let mut builder = builder.borrow_mut();
            if let Some(outputs) = replace(&mut builder, region.id(), instruction, inputs)? {
                return Ok::<_, ProgramError>(outputs);
            }

            let mut attached = Vec::with_capacity(instruction.regions().len());
            for &id in instruction.regions() {
                let source = region.with_id(id)?;
                attached.push(builder.import_program(rewrite_region(source, source.input_types(), replace)?));
            }
            let (operation, provenance) = (instruction.operation().clone(), instruction.provenance().clone());

            Ok(builder.add_instruction(operation, attached, inputs.to_vec(), Some(provenance))?.to_vec())
        },
    )?;

    let output_count = outputs.len();
    builder.into_inner().build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])
}

/// Appends the saved primal outputs to the inputs of the JVP and redirects their consumers.
///
/// A loop can produce both a saved value and a live tangent. Give the saved input a fresh identity so the
/// loop keeps its complete signature and any ordered checks. Selecting the tangent outputs later removes
/// computations that only supplied the saved values.
pub(crate) fn with_saved_outputs(
    program: PortableProgram,
    saved_outputs: &[usize],
) -> Result<PortableProgram, ProgramError> {
    if saved_outputs.is_empty() {
        return Ok(program);
    }

    let mut inputs = program.input_ids().to_vec();
    let mut atoms = program.atoms().to_vec();
    let mut saved = BTreeMap::new();
    for &index in saved_outputs {
        let input = AtomId::new(atoms.len());
        atoms.push(Atom::Variable(program.output_types()[index].clone()));
        inputs.push(input);
        saved.insert(program.output_ids()[index], input);
    }

    let instructions = program.instructions().iter().cloned().map(|instruction| {
        let (operation, mut inputs, outputs, regions, provenance) = instruction.into_parts();
        for input in &mut inputs {
            if let Some(&replacement) = saved.get(input) {
                *input = replacement;
            }
        }
        Instruction::new(operation, inputs, outputs, regions).with_provenance(provenance)
    });

    let entry = Region::new(atoms, inputs, program.output_ids().to_vec(), instructions.collect());
    with_entry_region(&program, entry)
}

/// Returns `program` with `entry` as its entry region and without the regions that this leaves unused.
fn with_entry_region<O: Operation<Type = ArrayIrType>>(
    program: &ValueProgram<O>,
    entry: Region<ArrayIrValue<Array>, O>,
) -> Result<ValueProgram<O>, ProgramError> {
    let mut regions = program.regions().iter().cloned().collect::<Vec<_>>();
    regions[program.entry().index()] = entry;
    Ok(RegionRef::new(&RegionArena::from_regions(regions)?, program.entry())?.to_program())
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{DynamicUpdateSliceOperation, MulOperation, UpdateSliceOperation};
    use ryft_macros::kernel;

    use super::*;

    #[test]
    fn test_normalized_kernel_new() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn product(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let x_tiles = x.tiles([2]);
            let w_tiles = w.tiles([2]);
            y.store(x_tiles.load([i]) * w_tiles.load([i + 1]));
        }

        let definition =
            product::definition(&ArrayType::new_static(DataType::F32, [4]), &ArrayType::new_static(DataType::F32, [6]))
                .unwrap();
        let kernel = NormalizedKernel::new(&definition, &[0]).unwrap();
        assert_eq!(
            kernel.call().parameters()[0].mapping().program().to_string(),
            indoc! {"
                lambda %0:dimension<program_0 ∈ [0, 2)> .
                let %1:dimension<2> = const 2
                    %2:dimension<program_0 * 2 ∈ [0, 3)> = dimension_mul %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(kernel.call().parameters()[1..], definition.operation().parameters()[1..]);
        assert_eq!(
            kernel.loads.to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[6]>, %2:ref<f32[2]>, %3:dimension<program_0 ∈ [0, 2)> .
                let %4:dimension<1> = const 1
                    %5:dimension<program_0 + 1 ∈ [1, 3)> = dimension_add %3 %4
                    %6:dimension<2> = const 2
                    %7:dimension<program_0 + 1 * 2 ∈ [2, 5)> = dimension_mul %5 %6
                    %8:f32[] = const 0.0
                    %9:f32[2] = tile_load [block_shape=[2], boundary=InBounds] %1 %7 %8
                in (%9)
            "}
            .trim_end(),
        );
        assert_eq!(
            kernel.body.to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[6]>, %2:ref<f32[2]>, %3:dimension<program_0 ∈ [0, 2)>, %4:f32[2] .
                let %5:f32[2] = reference_read %0
                    %6:f32[2] = mul %5 %4
                    () = reference_write %2 %6
                in ()
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_normalized_kernel_with_value_program_loads() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn scaled(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] factors: &Array,
            #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] weights: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = F32, shape = [2], block = [1], index = [i])] y: &mut Array,
            #[output(data_type = F32, shape = [2], block = [1], index = [i])] z: &mut Array,
        ) {
            let position = index.load();
            let factor = factors.dynamic_index(0, position).load();
            let weight = weights.dynamic_index(0, position).load_or(1.0);
            y.store(x.slice([0..1]).load() * weight.reshape([1]));
            let mut value = x.slice([1..2]).load();
            if i > 0 {
                value = value * factor.reshape([1]);
            }
            z.store(value);
        }

        // The cotangent of `x` has two blocks, so each load runs right before the first instruction that uses its
        // result. The mask and the padding of a masked load move along with it, and a load for a condition remains in
        // front of the condition. The two arrays share a dynamic index, which must be there for the earlier use.
        let [four, three] = [4, 3].map(|size| ArrayType::new_static(DataType::F32, [size]));
        let definition = scaled::definition(&four, &four, &three, &ArrayType::scalar(DataType::I32)).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0, 1]).unwrap();
        let signature = "lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]>, %3:ref<i32[]>, %4:ref<f32[1]>, \
                         %5:ref<f32[1]>, %6:ref<f32[2]>, %7:dimension<program_0 ∈ [0, 2)> .";
        assert_eq!(
            pullback.definitions()[0].body().to_string(),
            formatdoc! {"
                {signature}
                let %8:i32[] = reference_read %3
                    %9:bool[] = window_mask [transforms=[index(axis=0, index=dynamic)]] %2 %8
                    %10:f32[] = constant [value=1.0]
                    %11:f32[] = broadcast [output_type=f32[], output_axes=[]] %10
                    %12:bool[] = constant [value=true]
                    %13:bool[2] = broadcast [output_type=bool[2], output_axes=[]] %12
                    %14:f32[2] = zero [type=f32[2]]
                    %15:f32[2] = masked_load %2 %13 %14
                    %16:i32[] = reference_read %3
                    %17:f32[1] = dynamic_slice [sizes=[1]] %15 %16
                    %18:f32[] = reshape [shape=[]] %17
                    %19:f32[] = select %9 %18 %11
                    %20:f32[1] = reshape [shape=[1]] %19
                    %21:dimension<0> = const 0
                    %22:bool[] = compare [direction=GreaterThan] %7 %21
                    %23:f32[] = reference_read [transforms=[index(axis=0, index=dynamic)]] %1 %16
                    %24:f32[1] = condition %22 %23 [
                        true={{
                            lambda %0:f32[] .
                            let %1:f32[1] = reshape [shape=[1]] %0
                            in (%1)
                        }},
                        false={{
                            lambda %0:f32[] .
                            let %1:f32[1] = zero [type=f32[1]]
                            in (%1)
                        }},
                    ]
                    %25:f32[1] = reference_read %5
                    %26:f32[1] = condition %22 %25 %24 [
                        true={{
                            lambda %0:f32[1], %1:f32[1] .
                            let %2:f32[1] = mul %1 %0
                            in (%2)
                        }},
                        false={{
                            lambda %0:f32[1], %1:f32[1] .
                            in (%0)
                        }},
                    ]
                    () = reference_write [transforms=[slice(axes=[1:2])]] %6 %26
                    %27:f32[1] = reference_read %4
                    %28:f32[1] = mul %20 %27
                    () = reference_write [transforms=[slice(axes=[0:1])]] %6 %28
                in ()"},
        );
        let vector = |values: &[f32]| Array::vector(values.to_vec()).unwrap();
        let inputs = vec![
            vector(&[0.; 4]),
            vector(&[5., 6., 7., 8.]),
            vector(&[2., 3., 4.]),
            Array::scalar(1i32).unwrap(),
            vector(&[1., 2.]),
            vector(&[3., 4.]),
        ];
        assert_eq!(pullback.interpret(inputs, 2), Ok(vec![vector(&[3., 3., 2., 32.])]));
    }

    #[test]
    fn test_accumulated_output() {
        // Adds a value to the elements of a slice of the contents that a mask selects, and stores the sum to a slice.
        // The arguments are the start and the stride of the slice to read, the start of the slice to replace, and the
        // start of the part of the window that the mask belongs to.
        let accumulated = |start: usize, stride: usize, update_start: usize, mask_start: usize| {
            let r#type = |data_type, extent| ArrayIrType::Array(ArrayType::new_static(data_type, [extent]));
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let contents = builder.add_input(r#type(DataType::F32, 4));
            let value = builder.add_input(r#type(DataType::F32, 2));
            let mask = builder.add_input(r#type(DataType::Boolean, 2));
            let mut add = |operation: ArrayOperation<Array>, inputs: &[AtomId]| {
                builder.add_instruction(operation, vec![], inputs.to_vec(), None).unwrap()[0]
            };
            let slice = SliceOperation::new(vec![start], vec![start + stride + 1]).with_strides(vec![stride]).unwrap();
            let slice = add(ArrayOperation::Slice(slice), &[contents]);
            let sum = add(ArrayOperation::Add(AddOperation::new()), &[slice, value]);
            let selected = add(ArrayOperation::Select(SelectOperation::new()), &[mask, sum, slice]);
            let update = ArrayOperation::UpdateSlice(UpdateSliceOperation::new(vec![update_start]));
            let output = add(update, &[contents, selected]);
            let program: ValueProgram<ArrayIrOperation<Array>> =
                builder.build(vec![value, output], vec![Placeholder; 3], vec![Placeholder; 2]).unwrap();
            let window_masks = BTreeMap::from([(mask, vec![ArraySliceAxis::new(mask_start, 2, 1)])]);
            accumulated_output(program.entry_region_ref(), contents, &window_masks).unwrap()
        };

        assert_eq!(accumulated(1, 1, 1, 1), Some(1));
        assert_eq!(accumulated(1, 1, 2, 1), None);
        assert_eq!(accumulated(1, 2, 1, 1), None);
        assert_eq!(accumulated(1, 1, 1, 2), None);
    }

    #[test]
    fn test_output_blocks() {
        #[kernel(crate = "crate")]
        fn negated(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[output(data_type = F32, shape = [4, 3])] y: &mut Array,
        ) {
            y.store(-x.load());
        }

        let r#type = |extents: [usize; 2]| ArrayType::new_static(DataType::F32, extents);
        let definition = negated::definition(&r#type([4, 3])).unwrap();
        let parameter = &definition.operation().parameters()[1];
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let [array, row, rows, corner] =
            [[4, 3], [1, 3], [2, 3], [1, 1]].map(|extents| builder.add_input(ArrayIrType::Array(r#type(extents))));
        let index = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
        let mut add = |operation: ArrayOperation<Array>, inputs: &[AtomId]| {
            builder.add_instruction(operation, vec![], inputs.to_vec(), None).unwrap()[0]
        };
        let zeros = add(ArrayOperation::Zero(ZeroOperation::new(r#type([4, 3]))), &[]);
        let row_zeros = add(ArrayOperation::Zero(ZeroOperation::new(r#type([1, 3]))), &[]);
        let sum = || ArrayOperation::Add(AddOperation::new());
        let update = |starts: [usize; 2]| ArrayOperation::UpdateSlice(UpdateSliceOperation::new(starts.to_vec()));
        let dynamic_update = |allow_negative_indices| {
            let operation = DynamicUpdateSliceOperation::new().with_allow_negative_indices(allow_negative_indices);
            ArrayOperation::DynamicUpdateSlice(operation)
        };

        // These updates remain blocks for the whole window because they keep elements of an array, clamp negative
        // indices, or have a dynamic index for a slice with two rows.
        let whole = [
            add(update([1, 0]), &[array, rows]),
            add(dynamic_update(true), &[array, row, index, index]),
            add(dynamic_update(false), &[zeros, row, index, index]),
            add(dynamic_update(true), &[zeros, rows, index, index]),
        ];

        // The index of the first side is computed after the second side, and the row for it remains a single value.
        let partial_row = add(update([0, 1]), &[row_zeros, corner]);
        let doubled_rows = add(sum(), &[rows, rows]);
        let doubled_index = add(sum(), &[index, index]);
        let left = add(dynamic_update(true), &[zeros, partial_row, doubled_index, doubled_index]);
        let right = add(update([1, 0]), &[zeros, doubled_rows]);
        let total = add(sum(), &[left, right]);

        // The same array is part of a sum and another output.
        let shared = add(update([1, 0]), &[zeros, rows]);
        let shared_total = add(sum(), &[shared, array]);

        let outputs = [&whole[..], &[total, shared, shared_total]].concat();
        let program: ValueProgram<KernelOperation> =
            builder.build(outputs, vec![Placeholder; 5], vec![Placeholder; 7]).unwrap();
        let entry = program.entry_region_ref();
        let blocks =
            |output: AtomId, has_contents: bool| output_blocks(entry, output, parameter, &[], has_contents).unwrap();
        for value in whole.into_iter().chain([shared, shared_total]) {
            let path = ArrayReferenceTransformPath::root();
            assert_eq!(
                blocks(value, false),
                [OutputBlock { value, path, position: 14, needs_zeros: false, is_added: false }],
            );
        }

        // Both sides start from zeros if the window has no contents, and both are added to them otherwise.
        let axes = vec![ArraySliceAxis::new(1, 2, 1), ArraySliceAxis::new(0, 3, 1)];
        let slice = ArrayReferenceTransformPath::from_transforms(&[ArrayReferenceTransform::Slice { axes }], &[]);
        let row = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let row = ArrayReferenceTransformPath::from_transforms(&[row], &[ValueId::new(entry.id(), doubled_index)]);
        let [slice, row] = [slice.unwrap(), row.unwrap()];
        for has_contents in [false, true] {
            assert_eq!(
                blocks(total, has_contents),
                [
                    OutputBlock {
                        value: doubled_rows,
                        path: slice.clone(),
                        position: 8,
                        needs_zeros: !has_contents,
                        is_added: has_contents,
                    },
                    OutputBlock {
                        value: partial_row,
                        path: row.clone(),
                        position: 9,
                        needs_zeros: false,
                        is_added: true,
                    },
                ],
            );
        }
    }

    #[test]
    fn test_with_masked_reads() {
        #[kernel(crate = "crate", grid(i = 4))]
        fn ordered(
            #[input(data_type = F32, rank = 1, block = [4], index = [i], boundary = masked)] x: &Array,
            #[output(data_type = F32, shape = [8], block = [2], index = [i])] y: &mut Array,
        ) {
            y.store(x.slice([0..2]).load_or(0.0) + x.slice([2..4]).load_or(0.0));
        }
        #[kernel(crate = "crate", grid(i = 2, j = 2))]
        fn reversed(
            #[input(
                data_type = F32,
                rank = 1,
                block = [4],
                index = [2 * i + (x.shape()[0] / 7 - (j + 1))],
                boundary = masked,
            )]
            x: &Array,
            #[output(data_type = F32, shape = [8], block = [2], index = [2 * i + (x.shape()[0] / 7 - (j + 1))])]
            y: &mut Array,
        ) {
            y.store(x.slice([0..2]).load_or(0.0) + x.slice([2..4]).load_or(0.0));
        }
        #[kernel(crate = "crate", grid(i = 4))]
        fn repeated(
            #[input(data_type = F32, rank = 1, block = [4], index = [i % 3], boundary = masked)] x: &Array,
            #[output(data_type = F32, shape = [8], block = [2], index = [i])] y: &mut Array,
        ) {
            y.store(x.slice([0..2]).load_or(0.0) + x.slice([2..4]).load_or(0.0));
        }

        #[kernel(crate = "crate", grid(i = 4))]
        fn overlapping(
            #[input(data_type = F32, rank = 1, block = [4], index = [i], boundary = masked)] x: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = F32, shape = [8], block = [2], index = [i])] y: &mut Array,
        ) {
            let element = x.dynamic_index(0, index.load()).load_or(0.0).broadcast([2], []);
            y.store(element + x.slice([0..2]).load_or(0.0) + x.slice([1..3]).load_or(0.0));
        }

        // The last window has only two elements of the array. If the windows repeat, then the last grid point can have
        // a complete window although an earlier one does not.
        let loads = |definition: &KernelDefinition, reference: &str| {
            let body = definition.body().to_string();
            let is_load = |line: &&str| line.contains("masked_load ") || line.contains("reference_read ");
            let loads = body.lines().filter(is_load).filter(|line| line.contains(reference));
            loads.map(|line| line.trim().to_owned()).collect::<Vec<_>>()
        };
        let normalized = |definition: KernelDefinition| {
            let kernel = NormalizedKernel::new(&definition, &[0]).unwrap();
            let body =
                kernel.body.map_operations(|operation| Ok(KernelOperation::Portable(operation.clone()))).unwrap();
            with_masked_reads(&KernelDefinition::new(kernel.call, body).unwrap()).unwrap()
        };
        let definition = normalized(ordered::definition(&ArrayType::new_static(DataType::F32, [14])).unwrap());
        assert_eq!(
            loads(&definition, " %0"),
            [
                "let %3:f32[2] = reference_read [transforms=[slice(axes=[0:2])]] %0",
                "%7:f32[2] = masked_load [transforms=[slice(axes=[2:4])]] %0 %5 %6",
            ],
        );

        // The reversed digit puts the partial window at (1, 0). It needs the same mask as the ordered traversal.
        let reversed = reversed::definition(&ArrayType::new_static(DataType::F32, [14])).unwrap();
        reversed.verify_with_limit(0).unwrap();
        assert_eq!(
            loads(&normalized(reversed), " %0"),
            [
                "let %4:f32[2] = reference_read [transforms=[slice(axes=[0:2])]] %0",
                "%8:f32[2] = masked_load [transforms=[slice(axes=[2:4])]] %0 %6 %7",
            ],
        );

        let definition = normalized(repeated::definition(&ArrayType::new_static(DataType::F32, [10])).unwrap());
        assert_eq!(
            loads(&definition, " %0"),
            [
                "%6:f32[2] = masked_load [transforms=[slice(axes=[0:2])]] %0 %4 %5",
                "%10:f32[2] = masked_load [transforms=[slice(axes=[2:4])]] %0 %8 %9",
            ],
        );

        // The transpose adds all but the first block to the contents of its output window. The position of a dynamic
        // index is unknown.
        let [vector, index] = [ArrayType::new_static(DataType::F32, [14]), ArrayType::scalar(DataType::I32)];
        let definition = overlapping::definition(&vector, &index).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        assert_eq!(
            loads(&pullback.definitions()[0], " %3"),
            [
                "%7:f32[2] = reference_read [transforms=[slice(axes=[0:2])]] %3",
                "%16:f32[] = masked_load [transforms=[index(axis=0, index=dynamic)]] %3 %14 %15 %12",
            ],
        );
    }

    #[test]
    fn test_concatenated_updates() {
        let matrix = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3, 4]));
        let update = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 2]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let array = builder.add_input(matrix.clone());
        let update = builder.add_input(update);
        let ArrayIrType::Array(matrix) = matrix else { unreachable!() };
        let zero = ArrayOperation::Zero(ZeroOperation::new(matrix));
        let zero = builder.add_instruction(zero, vec![], vec![], None).unwrap()[0];
        let outputs = [(array, [0, 1]), (zero, [1, 0])].map(|(array, starts)| {
            let operation = ArrayOperation::UpdateSlice(UpdateSliceOperation::new(starts.to_vec()));
            builder.add_instruction(operation, vec![], vec![array, update], None).unwrap()[0]
        });
        let program = builder.build(outputs.to_vec(), vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        assert_eq!(
            concatenated_updates(&program).unwrap().to_string(),
            indoc! {"
                lambda %0:f32[3, 4], %1:f32[2, 2] .
                let %2:f32[3, 4] = zero [type=f32[3, 4]]
                    %3:f32[2, 1] = slice [start_indices=[0, 0], limits=[2, 1]] %0
                    %4:f32[2, 1] = slice [start_indices=[0, 3], limits=[2, 4]] %0
                    %5:f32[2, 4] = concatenate [axis=1] %3 %1 %4
                    %6:f32[1, 4] = slice [start_indices=[2, 0], limits=[3, 4]] %0
                    %7:f32[3, 4] = concatenate [axis=0] %5 %6
                    %8:f32[2, 2] = zero [type=f32[2, 2]]
                    %9:f32[2, 4] = concatenate [axis=1] %1 %8
                    %10:f32[1, 4] = zero [type=f32[1, 4]]
                    %11:f32[3, 4] = concatenate [axis=0] %10 %9
                in (%7, %11)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_rewrite_region() {
        // Both branches of the condition are the same region. The result has a copy of it for each branch.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2])));
        let double = ArrayOperation::Add(AddOperation::new());
        let double = builder.add_instruction(double, vec![], vec![input, input], None).unwrap()[0];
        let branch: ValueProgram<KernelOperation> =
            builder.build(vec![double], vec![Placeholder], vec![Placeholder]).unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let predicate = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let input = builder.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2])));
        let branch = builder.import_program(branch);
        let condition = ArrayIrOperation::Condition(ConditionOperation::new());
        let output = builder.add_instruction(condition, vec![branch; 2], vec![predicate, input], None).unwrap()[0];
        let program: ValueProgram<KernelOperation> =
            builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap();

        let entry = program.entry_region_ref();
        let rewritten = rewrite_region(entry, entry.input_types(), &mut |builder, _, instruction, inputs| {
            let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = instruction.operation()
            else {
                return Ok(None);
            };
            let product = ArrayOperation::Mul(MulOperation::new());
            Ok(Some(vec![stage(builder, instruction, product, inputs.to_vec())?]))
        });
        assert_eq!(
            rewritten.unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[2] .
                let %2:f32[2] = condition %0 %1 [
                    true={
                        lambda %0:f32[2] .
                        let %1:f32[2] = mul %0 %0
                        in (%1)
                    },
                    false={
                        lambda %0:f32[2] .
                        let %1:f32[2] = mul %0 %0
                        in (%1)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }
}
