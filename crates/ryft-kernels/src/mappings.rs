//! Block mappings, which select the window of a full array that each program of a kernel call accesses.
//!
//! Every [`KernelParameter`](crate::KernelParameter) of a kernel call owns a [`BlockMapping`], which consists of a
//! pure dimension program (i.e., an ordinary Ryft [`FlatProgram`] over dimension values), a static block shape, and
//! a [`BoundaryPolicy`]. The inputs of the program are the grid coordinates of one program followed by the scalar
//! prefetched dimensions of the call, and its outputs are one element start per block axis (i.e., element offsets,
//! not tile numbers). The window of that program starts at those element starts and has the block shape as its
//! extents. Block extents are logical, so they include any coordinates that a masked window must exclude.
//!
//! [`BlockMapping::new`] admits only dimension values and dimension operations without attached regions, including
//! dimension requirements. A mapping therefore contains no arrays, references, or control flow, and it can have no
//! reference or device effect. Its arithmetic is the checked dimension arithmetic of `ryft-core`, so overflow is
//! reported as an error instead of wrapping.
//!
//! # Boundaries and Evaluation
//!
//! A window may extend past the end of its full array (e.g., the last tile of an extent that the block
//! extent does not divide). [`BoundaryPolicy::InBounds`] requires every window to lie within the full array, and
//! [`BoundaryPolicy::Masked`] admits such windows but requires consumers to mask the invalid coordinates before any
//! memory access. [`BlockMapping::evaluate`] interprets a mapping for concrete inputs and a concrete full array shape
//! and returns a [`BlockWindow`], which holds the original element starts, the slice that selects the valid
//! intersection with the full array, and whether the window requires a mask. It rejects an out-of-bounds window under
//! [`BoundaryPolicy::InBounds`], so that policy is checked whenever a window is evaluated rather than proved when the
//! mapping is constructed. [`BlockMapping::has_total_windows`] proves from the bounds of the mapping output types that
//! these checks pass for every binding, which lets a kernel call that cannot fail them declare no assertion of its own.
//! Eager tile loads and stores use the same per-axis validation as mapping evaluation. A window limit beyond
//! [`MAX_DIMENSION_EXTENT`] fails under either policy, even for a fully masked tile. [`BlockWindow::overlap`]
//! compares the valid intersections of two windows.
//!
//! # Separable Tiling
//!
//! [`BlockMapping::tiling_axes`] recognizes mappings whose windows tile the full array separably, which lets consumers
//! reason about every grid point at once instead of evaluating the mapping at each one. It recognizes a mapping only
//! when every instruction is a dimension constant or a dimension multiplication that contributes to one of the mapping
//! outputs, and when every output has one of the following forms:
//!
//!   - A constant zero start, along which the mapping does not tile.
//!   - An input itself, when the block extent of that axis is `1`.
//!   - The product of an input and a positive constant equal to the block extent of that axis, in either input order.
//!
//! Any other form, including an unused instruction, leaves the whole mapping unrecognized. This includes a non-zero
//! constant start (e.g., a specialized prefetched block index), because consumers rely on a start along an axis that
//! does not tile being zero (e.g., to treat such a window as covering its array from the beginning). The proof
//! describes indexing only, so callers still check concrete bounds, repeated or unused grid axes, coverage,
//! and access policy.
//!
//! Each recognized output identifies a mapping input or a constant zero start. Before prefetch specialization, that
//! input can supply either a grid coordinate or a prefetched value. After specialization, only grid coordinates remain
//! as inputs. Several block axes may use the same input. For example, diagonal element starts `(i, i)` with blocks of
//! one element give `Some(vec![Some(0), Some(0)])`, although the windows cover only the diagonal.
//! [`validate_kernel_initialization`](crate::validate_kernel_initialization) qualifies a parameter without enumerating
//! the grid only when its mapping is recognized and each selected grid coordinate occurs once. Otherwise, it evaluates
//! the mapping at every grid point, subject to the `maximum_programs` bound.
//!
//! # Specialization and Identity
//!
//! [`BlockMapping::specialize`] binds the trailing inputs of a mapping (e.g., its scalar prefetched dimensions) to
//! constants and leaves the leading grid coordinates as inputs. It executes arithmetic whose inputs are all constants,
//! folds algebraic identities and singleton outputs, and rebuilds every remaining dimension operation from the types of
//! its actual inputs while materializing constants lazily on demand, so the specialized mapping has exact bounds, no
//! dead constant atoms, and requires a runtime assertion only where a failure remains possible (e.g., a start
//! `prefetch * 128` becomes a constant start).
//!
//! Two mappings are equal when their programs have the same region content identity and their block shapes and boundary
//! policies agree. Programs do not implement equality, and region content identity lets mappings key caches without
//! comparing program bodies. Every content changing construction mints a new identity and every content preserving copy
//! keeps it, so equality is exact for clones and conservative otherwise. Mappings built from separately constructed but
//! equal programs compare unequal, which affects only caching and never correctness.

use std::fmt::Display;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram,
};
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArraySliceAxis, Atom, AtomId, Context,
    Dimension, DimensionAddOperation, DimensionDivOperation, DimensionError, DimensionMaxOperation,
    DimensionMinOperation, DimensionMulOperation, DimensionOperation, DimensionPowOperation, DimensionRefinements,
    DimensionRemOperation, DimensionSubOperation, DimensionValue, EagerContext, FlatProgram, InstructionId,
    MAX_DIMENSION_EXTENT, Operation, OperationFoldReplacement, Parameter, Placeholder, Program, ProgramBuilder,
    ProgramError, ProgramKey, ReferenceViewOverlap, SemanticKeyEncoder, Shape, TypeError, Typed, TypedProgram,
};
use ryft_macros::Parameter;

use crate::calls::KernelError;
use crate::serialization::KernelSerializationError;

/// Errors from validating or specializing a block mapping and from selecting a concrete block window.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum BlockMappingError {
    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error("block mapping atom `{atom}` must be a dimension, but has type `{type}`")]
    NonDimensionAtom { atom: AtomId, r#type: ArrayIrType },

    #[error(
        "block mapping instruction {instruction} applies `{operation}`, which is not a supported straight-line \
         dimension operation"
    )]
    UnsupportedOperation { instruction: InstructionId, operation: &'static str },

    #[error("block mapping output count {actual} differs from block rank {expected}")]
    OutputCountMismatch { expected: usize, actual: usize },

    #[error("block shape has rank {block_rank} but the array has rank {array_rank}")]
    RankMismatch { block_rank: usize, array_rank: usize },

    #[error("block mapping specialization value count {value_count} exceeds the mapping input count {input_count}")]
    TooManySpecializationValues { input_count: usize, value_count: usize },

    #[error("block mapping input {bound_input} shares a dimension identity with remaining input {remaining_input}")]
    SharedSpecializationIdentity { bound_input: usize, remaining_input: usize },

    #[error("invalid block extent on axis {axis}: {source}")]
    InvalidBlockExtent { axis: usize, source: DimensionError },

    #[error("invalid array extent on axis {axis}: {source}")]
    InvalidArrayExtent { axis: usize, source: DimensionError },

    #[error(
        "window start {start} plus block extent {block_extent} exceeds the maximum dimension extent \
         {MAX_DIMENSION_EXTENT} on array axis {axis}"
    )]
    WindowLimitOverflow { axis: usize, start: usize, block_extent: usize },

    #[error("block window `{start}..{limit}` extends beyond extent {extent} on array axis {axis}")]
    OutOfBounds { axis: usize, start: usize, limit: usize, extent: usize },
}

/// Required handling of a window that crosses a full array boundary.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Parameter, Serialize, Deserialize)]
pub enum BoundaryPolicy {
    /// Every selected coordinate must belong to the full array.
    #[default]
    InBounds,

    /// Consumers must explicitly mask invalid coordinates before memory access. This policy does not authorize
    /// unguarded out-of-bounds execution or choose a padding value for loads.
    Masked,
}

impl BoundaryPolicy {
    /// Returns the part of the requested window along `axis` that lies inside the array.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::InvalidArrayExtent`] when `extent` exceeds [`MAX_DIMENSION_EXTENT`] and
    /// [`BlockMappingError::WindowLimitOverflow`] when the exclusive window limit exceeds it. Under [`Self::InBounds`],
    /// a limit beyond the array extent returns [`BlockMappingError::OutOfBounds`], including for an empty window.
    pub(crate) fn window_axis(
        self,
        axis: usize,
        start: usize,
        block_extent: usize,
        extent: usize,
    ) -> Result<ArraySliceAxis, BlockMappingError> {
        DimensionValue::constant(extent).map_err(|source| BlockMappingError::InvalidArrayExtent { axis, source })?;

        let limit = start
            .checked_add(block_extent)
            .filter(|&limit| limit <= MAX_DIMENSION_EXTENT)
            .ok_or(BlockMappingError::WindowLimitOverflow { axis, start, block_extent })?;

        if self == Self::InBounds && limit > extent {
            return Err(BlockMappingError::OutOfBounds { axis, start, limit, extent });
        }

        Ok((start.min(extent)..limit.min(extent)).into())
    }
}

impl Display for BoundaryPolicy {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::InBounds => "in_bounds",
            Self::Masked => "masked",
        })
    }
}

/// Immutable dimension program returning one element start per axis of a statically shaped block. Program inputs retain
/// their canonical dimension identities and bounds. Supplying concrete bindings checks those bounds through ordinary
/// program interpretation, and checked arithmetic errors propagate without wrapping indices. The program contains only
/// dimension atoms and dimension family operations, including dimension requirements.
///
/// Two mappings compare equal and hash identically when their programs share the same region content identity and their
/// block shapes and boundary policies agree. Every construction that changes the contents of a program mints a new
/// region content identity and every copy that preserves them retains it, so equality is exact for clones and
/// conservative across separately constructed programs, which affects only caching and never correctness.
#[derive(Clone, Debug)]
pub struct BlockMapping {
    /// Validated pure program, whose outputs are element starts rather than tile numbers.
    program: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>,

    /// Logical extents of each block, including any explicitly masked coordinates.
    block_shape: Vec<usize>,

    /// Required treatment of coordinates outside the full array.
    boundary_policy: BoundaryPolicy,
}

impl BlockMapping {
    /// Validates a mapping with one output per block axis whose atoms are all dimensions. Zero extent blocks and rank-0
    /// blocks are allowed. Every instruction is checked, including instructions whose results are unused.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::OutputCountMismatch`] when the number of outputs differs from the block
    /// rank, [`BlockMappingError::InvalidBlockExtent`] when a block extent exceeds [`MAX_DIMENSION_EXTENT`],
    /// [`BlockMappingError::UnsupportedOperation`] for an instruction that is not a regionless dimension operation,
    /// and [`BlockMappingError::NonDimensionAtom`] for an atom that is not a dimension.
    pub fn new(
        program: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>,
        block_shape: Vec<usize>,
        boundary_policy: BoundaryPolicy,
    ) -> Result<Self, BlockMappingError> {
        Self::validate_block_shape(&block_shape, program.output_ids().len())?;

        let region = program.entry_region_ref();
        for (index, instruction) in region.instructions().iter().enumerate() {
            if !matches!(instruction.operation(), ArrayIrOperation::Dimension(_)) || !instruction.regions().is_empty() {
                return Err(BlockMappingError::UnsupportedOperation {
                    instruction: InstructionId::new(region.id(), index),
                    operation: instruction.operation().name(),
                });
            }
        }

        for (index, atom) in region.atoms().iter().enumerate() {
            if !matches!(atom.r#type().as_ref(), ArrayIrType::Dimension(_)) {
                return Err(BlockMappingError::NonDimensionAtom {
                    atom: AtomId::new(index),
                    r#type: atom.r#type().into_owned(),
                });
            }
        }

        Ok(Self { program, block_shape, boundary_policy })
    }

    /// Returns this mapping with `block_shape` as its logical block shape.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::OutputCountMismatch`] when the number of mapping outputs differs from
    /// `block_shape.len()`, and [`BlockMappingError::InvalidBlockExtent`] when an extent in `block_shape` exceeds
    /// [`MAX_DIMENSION_EXTENT`].
    #[inline]
    pub fn with_block_shape(self, block_shape: Vec<usize>) -> Result<Self, BlockMappingError> {
        Self::new(self.program, block_shape, self.boundary_policy)
    }

    /// Returns this mapping with `boundary_policy` as its full array boundary policy.
    #[inline]
    pub fn with_boundary_policy(mut self, boundary_policy: BoundaryPolicy) -> Self {
        self.boundary_policy = boundary_policy;
        self
    }

    /// Returns the validated immutable mapping program for tracing, specialization, or lowering.
    #[inline]
    pub fn program(&self) -> &FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> {
        &self.program
    }

    /// Returns the static logical shape, including coordinates that require masking.
    #[inline]
    pub fn block_shape(&self) -> &[usize] {
        &self.block_shape
    }

    /// Returns the block rank (i.e., the number of block axes and mapping outputs).
    #[inline]
    pub fn rank(&self) -> usize {
        self.block_shape.len()
    }

    /// Returns the required full array boundary handling.
    #[inline]
    pub fn boundary_policy(&self) -> BoundaryPolicy {
        self.boundary_policy
    }

    /// Returns whether the window checks of [`Self::evaluate`] pass for every binding that the mapping input types
    /// admit and for every full array of shape `array_shape`. The proof uses only the bounds of the mapping output
    /// types, which the checked dimension operations of `ryft-core` derive from the bounds of their inputs. Along each
    /// axis, the largest start that its type admits plus the block extent must not exceed [`MAX_DIMENSION_EXTENT`], and
    /// neither may any extent that the array admits along that axis. Under [`BoundaryPolicy::InBounds`], that limit
    /// must also not exceed the smallest extent that the array admits along that axis. A start type without a finite
    /// upper bound, a dynamic array extent without one, and a shape whose rank differs from the block rank all leave
    /// the checks unproven.
    ///
    /// This covers the checks that follow the mapping program and not failures of the program itself (e.g.,
    /// a division by zero), which the effects of the program declare. For example, the whole array windows of
    /// [`whole_array_parameter`](crate::whole_array_parameter) and the tiles `i * 2` of a `[4]` array over a grid
    /// of two programs pass, while the same tiles over a grid of three programs pass only when masked.
    pub fn has_total_windows(&self, array_shape: &Shape) -> bool {
        array_shape.rank() == self.block_shape.len()
            && self.program.output_types().iter().zip(&self.block_shape).zip(array_shape.dimensions()).all(
                |((r#type, &size), extent)| {
                    let ArrayIrType::Dimension(r#type) = r#type else {
                        unreachable!("validated mapping outputs are dimensions");
                    };

                    let (minimum, maximum) = match extent {
                        Dimension::Static(extent) => (*extent, Some(*extent)),
                        Dimension::Dynamic(variable) => {
                            (variable.bounds().lower(), variable.bounds().upper().map(|upper| upper - 1))
                        }
                    };

                    r#type.maximum_extent().and_then(|start| start.checked_add(size)).is_some_and(|limit| {
                        limit <= MAX_DIMENSION_EXTENT
                            && maximum.is_some_and(|maximum| maximum <= MAX_DIMENSION_EXTENT)
                            && (self.boundary_policy == BoundaryPolicy::Masked || limit <= minimum)
                    })
                },
            )
    }

    /// Recognizes separable tiling and returns one entry per block axis. `Some(i)` means that the element start is
    /// the value of mapping input `i` multiplied by the block extent along that axis. The mapping inputs are the grid
    /// coordinates followed by any prefetched values. An entry of [`None`] means that the start is a constant zero.
    /// A positive block extent is required for a varying start, and a unit extent admits the input directly. Constants
    /// may be stored as constant atoms or dimension constant instructions. An unrecognized expression returns [`None`]
    /// for the complete mapping.
    ///
    /// This describes indexing only, so callers still check concrete bounds, repeated or unused grid axes, coverage,
    /// and access policy. Several block axes can use the same mapping input (e.g., `Some(vec![Some(0), Some(0)])` for
    /// the diagonal element starts `(i, i)` with blocks of one element), and kernel qualification enumerates the grid
    /// for such a mapping. Every instruction must contribute to a recognized output, so this proof never skips a dead
    /// arithmetic instruction or a runtime dimension requirement that ordinary mapping evaluation would execute.
    pub fn tiling_axes(&self) -> Option<Vec<Option<usize>>> {
        if self.program.instructions().iter().any(|instruction| {
            instruction.outputs().len() != 1
                || !matches!(
                    instruction.operation(),
                    ArrayIrOperation::Dimension(DimensionOperation::Constant(_) | DimensionOperation::Mul(_)),
                )
        }) {
            return None;
        }

        let constant_extent = |atom: AtomId| -> Option<(usize, Option<usize>)> {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = &self.program.atoms()[atom.index()] {
                return Some((value.extent(), None));
            }

            let (index, instruction) = self
                .program
                .instructions()
                .iter()
                .enumerate()
                .find(|(_, instruction)| instruction.outputs() == [atom])?;

            if let ArrayIrOperation::Dimension(DimensionOperation::Constant(constant)) = instruction.operation() {
                return Some((constant.value().extent(), Some(index)));
            }

            None
        };

        let mut used_instructions = vec![false; self.program.instructions().len()];
        let input_indices = self
            .program
            .output_ids()
            .iter()
            .zip(&self.block_shape)
            .map(|(&output, &extent)| {
                if let Some((0, constant_instruction)) = constant_extent(output) {
                    if let Some(constant_instruction) = constant_instruction {
                        used_instructions[constant_instruction] = true;
                    }
                    return Some(None);
                }

                if extent == 1
                    && let Some(input) = self.program.input_ids().iter().position(|&input| input == output)
                {
                    return Some(Some(input));
                }

                if extent == 0 {
                    return None;
                }

                let (index, instruction) = self
                    .program
                    .instructions()
                    .iter()
                    .enumerate()
                    .find(|(_, instruction)| instruction.outputs() == [output])?;
                if !matches!(instruction.operation(), ArrayIrOperation::Dimension(DimensionOperation::Mul(_))) {
                    return None;
                }

                let inputs = instruction.inputs();
                for (value, factor) in [(inputs[0], inputs[1]), (inputs[1], inputs[0])] {
                    if let Some(input) = self.program.input_ids().iter().position(|&input| input == value)
                        && let Some((factor_extent, constant_instruction)) = constant_extent(factor)
                        && factor_extent == extent
                    {
                        if let Some(constant_instruction) = constant_instruction {
                            used_instructions[constant_instruction] = true;
                        }
                        used_instructions[index] = true;
                        return Some(Some(input));
                    }
                }

                None
            })
            .collect::<Option<Vec<_>>>()?;

        used_instructions.iter().all(|&used| used).then_some(input_indices)
    }

    /// Interprets dimension bindings and intersects the resulting block with the concrete full array shape. The
    /// returned valid transform selects only valid memory, and the original starts remain available for constructing
    /// explicit masks.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Dimension bindings in the mapping program's input order.
    ///   - `array_shape`: Concrete full array extents in block axis order.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::RankMismatch`] when `array_shape.len()` differs from [`Self::rank`],
    /// [`BlockMappingError::Program`] when interpreting the mapping program rejects `inputs` or fails a checked
    /// dimension operation, [`BlockMappingError::InvalidArrayExtent`] when an extent in `array_shape` exceeds
    /// [`MAX_DIMENSION_EXTENT`], [`BlockMappingError::WindowLimitOverflow`] when a computed window limit exceeds
    /// that maximum, and [`BlockMappingError::OutOfBounds`] when a window extends beyond `array_shape` under
    /// [`BoundaryPolicy::InBounds`].
    pub fn evaluate(&self, inputs: &[DimensionValue], array_shape: &[usize]) -> Result<BlockWindow, BlockMappingError> {
        if array_shape.len() != self.rank() {
            return Err(BlockMappingError::RankMismatch { block_rank: self.rank(), array_rank: array_shape.len() });
        }

        let outputs = self.program.interpret(inputs.iter().cloned().map(ArrayIrValue::Dimension).collect())?;
        let mut starts = Vec::with_capacity(outputs.len());
        let mut axes = Vec::with_capacity(outputs.len());
        let mut requires_mask = false;
        for (axis, ((output, &block_extent), &extent)) in
            outputs.into_iter().zip(&self.block_shape).zip(array_shape).enumerate()
        {
            let ArrayIrValue::Dimension(start) = output else {
                unreachable!("validated mapping outputs are dimensions");
            };
            let start = start.extent();
            let valid_axis = self.boundary_policy.window_axis(axis, start, block_extent, extent)?;
            requires_mask |= valid_axis.start() != start || valid_axis.size() != block_extent;
            starts.push(start);
            axes.push(valid_axis);
        }

        Ok(BlockWindow { starts, valid_transform: ArrayReferenceTransform::Slice { axes }, requires_mask })
    }

    /// Binds trailing static dimension parameters to canonical constants, leaving earlier grid coordinates as inputs.
    /// Every bound value is checked against the bounds of its parameter, and parameters that share one identity must
    /// receive equal values. A bound parameter cannot share its identity with a remaining grid input, because that
    /// would impose a runtime equality which constant substitution alone cannot preserve.
    ///
    /// The instructions are then rebuilt in program order, because dimension operations derive their bounds and their
    /// runtime assertion effect from the input types that they were constructed for. An instruction whose inputs are
    /// all constants is executed through the ordinary eager interpreter and replaced by its constant result, like known
    /// work in partial evaluation. Every other instruction is reconstructed through the checked `ryft-core` constructor
    /// of its operation from the types of its actual inputs and folded when `ryft-core` proves an identity or singleton
    /// replacement, while constants are materialized lazily only when a remaining instruction or output uses them.
    /// Singleton static outputs also propagate their exact values into subsequent instructions, so refined bounds and
    /// constants propagate through chains of arithmetic and an operation requires a runtime assertion only when its
    /// actual inputs leave a failure possible. No reference or device effect can occur in a validated mapping.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::TooManySpecializationValues`] when `values` has more elements than the mapping
    /// has inputs, [`BlockMappingError::SharedSpecializationIdentity`] when a bound input shares a dimension
    /// identity with a remaining input, and [`BlockMappingError::Program`] when a value lies outside the bounds
    /// of its parameter, when bound values disagree on a shared identity, when checked arithmetic over constant
    /// inputs fails (e.g., overflow, underflow of a plain subtraction, or division by zero), and when a rebuilt
    /// operation rejects the bounds of its actual inputs (e.g., a subtraction whose right-hand side input always
    /// exceeds its left-hand side input).
    pub fn specialize(&self, values: &[DimensionValue]) -> Result<Self, BlockMappingError> {
        let input_count = self.program.input_ids().len();
        let remaining = input_count
            .checked_sub(values.len())
            .ok_or(BlockMappingError::TooManySpecializationValues { input_count, value_count: values.len() })?;
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();

        // Each source atom maps to an atom of the new program, to a constant value, or to both. Remaining inputs are
        // added first, and every constant, including bound specialization values, is materialized on first use by a
        // surviving instruction or output so folded instructions leave no dead constant atoms behind.
        let mut atoms = vec![None; self.program.atoms().len()];
        let mut constants = self.program.atoms().iter().map(|atom| atom.as_constant().cloned()).collect::<Vec<_>>();
        let input_types = self.program.input_types().into_owned();
        for (input, r#type) in self.program.input_ids().iter().zip(&input_types[..remaining]) {
            atoms[input.index()] = Some(builder.add_input(r#type.clone()));
        }

        let mut bindings = DimensionRefinements::default();
        for (offset, (formal, value)) in input_types[remaining..].iter().zip(values).enumerate() {
            let ArrayIrType::Dimension(formal) = formal else {
                unreachable!("validated mapping inputs are dimensions");
            };

            let position = remaining + offset;

            for (input, r#type) in input_types[..remaining].iter().enumerate() {
                let ArrayIrType::Dimension(r#type) = r#type else {
                    unreachable!("validated mapping inputs are dimensions");
                };
                if formal.variable().is_some() && r#type.variable() == formal.variable() {
                    return Err(BlockMappingError::SharedSpecializationIdentity {
                        bound_input: position,
                        remaining_input: input,
                    });
                }
            }

            let value = DimensionValue::new(formal.clone(), value.extent())
                .map_err(TypeError::from)
                .map_err(ProgramError::from)?;

            if let Some(variable) = formal.variable() {
                bindings.record_declared_extent(variable, value.extent()).map_err(ProgramError::from)?;
            }

            let input = self.program.input_ids()[position].index();
            constants[input] = Some(ArrayIrValue::Dimension(value));
        }

        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        for instruction in self.program.instructions() {
            let values = instruction
                .inputs()
                .iter()
                .map(|input| constants[input.index()].clone())
                .collect::<Option<Vec<_>>>();
            if let Some(values) = values {
                let outputs = context.bind(instruction.operation().clone(), Vec::new(), &values)?;
                for (output, value) in instruction.outputs().iter().zip(outputs) {
                    constants[output.index()] = Some(value);
                }
                continue;
            }

            let input_types = instruction
                .inputs()
                .iter()
                .map(|input| {
                    let r#type = match atoms[input.index()] {
                        Some(atom) => builder.atoms()[atom.index()].r#type().into_owned(),
                        None => constants[input.index()]
                            .as_ref()
                            .unwrap_or_else(|| unreachable!("unmapped mapping atoms are constants"))
                            .r#type()
                            .into_owned(),
                    };
                    let ArrayIrType::Dimension(r#type) = r#type else {
                        unreachable!("validated mapping atoms are dimensions");
                    };
                    r#type
                })
                .collect::<Vec<_>>();

            let ArrayIrOperation::Dimension(operation) = instruction.operation() else {
                unreachable!("validated mapping instructions are dimension operations");
            };

            // A constant has no inputs and so always folds above, and saturating subtraction is total and stores no
            // input metadata, so neither needs to be rebuilt.
            let operation = ArrayIrOperation::<Array>::Dimension(match operation {
                DimensionOperation::Constant(_) => unreachable!("constant operations have no inputs and fold above"),
                DimensionOperation::Max(_) => {
                    DimensionMaxOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Min(_) => {
                    DimensionMinOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Add(_) => {
                    DimensionAddOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Sub(_) => {
                    DimensionSubOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::SaturatingSub(_) => operation.clone(),
                DimensionOperation::Mul(_) => {
                    DimensionMulOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Div(_) => {
                    DimensionDivOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Rem(_) => {
                    DimensionRemOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
                DimensionOperation::Pow(_) => {
                    DimensionPowOperation::new(&input_types[0], &input_types[1]).map_err(ProgramError::from)?.into()
                }
            });

            let ir_input_types = input_types.into_iter().map(ArrayIrType::Dimension).collect::<Vec<_>>();

            operation.validate_region_interfaces(&[])?;
            let output_types = operation.infer_output_types(&ir_input_types, &[]).map_err(ProgramError::from)?;

            if let Some(replacements) = operation
                .resolve_fold::<ArrayIrValue<Array>>(&ir_input_types, &[], &output_types)
                .map_err(ProgramError::from)?
            {
                for (output, replacement) in instruction.outputs().iter().zip(replacements) {
                    match replacement {
                        OperationFoldReplacement::Input(index) => {
                            let input = instruction.inputs()[index].index();
                            atoms[output.index()] = atoms[input];
                            constants[output.index()] = constants[input].clone();
                        }
                        OperationFoldReplacement::Constant(constant) => {
                            constants[output.index()] = Some(constant);
                        }
                    }
                }
                continue;
            }

            let inputs = instruction
                .inputs()
                .iter()
                .map(|input| {
                    let index = input.index();
                    *atoms[index].get_or_insert_with(|| {
                        let value = constants[index]
                            .clone()
                            .unwrap_or_else(|| unreachable!("unmapped mapping atoms are constants"));
                        builder.add_constant(value)
                    })
                })
                .collect::<Vec<_>>();

            let outputs =
                builder.add_instruction(operation, vec![], inputs, Some(instruction.provenance().clone()))?.to_vec();

            for (output, atom) in instruction.outputs().iter().zip(outputs) {
                atoms[output.index()] = Some(atom);

                let Atom::Variable(ArrayIrType::Dimension(dimension_type)) = &builder.atoms()[atom.index()] else {
                    unreachable!("validated mapping instruction outputs are dimension variables");
                };

                if let Some(extent) = dimension_type.extent() {
                    constants[output.index()] = Some(ArrayIrValue::Dimension(
                        DimensionValue::new(dimension_type.clone(), extent)
                            .map_err(TypeError::from)
                            .map_err(ProgramError::from)?,
                    ));
                }
            }
        }

        let outputs = self
            .program
            .output_ids()
            .iter()
            .map(|output| {
                let index = output.index();
                *atoms[index].get_or_insert_with(|| {
                    let value = constants[index]
                        .clone()
                        .unwrap_or_else(|| unreachable!("unmapped mapping atoms are constants"));
                    builder.add_constant(value)
                })
            })
            .collect();

        let program =
            builder.build(outputs, vec![Placeholder; remaining], vec![Placeholder; self.block_shape.len()])?;

        Self::new(program, self.block_shape.clone(), self.boundary_policy)
    }

    /// Returns whether the window checks of [`Self::evaluate`] pass for every coordinate admitted by both
    /// `grid_extents` and the leading mapping input types, every binding admitted by any remaining mapping input
    /// types, and every full array of shape `array_shape`.
    ///
    /// [`KernelCallOperation::specialize_grid`](crate::KernelCallOperation::specialize_grid) replaces dynamic grid
    /// extents with static ones without rewriting the mapping programs, so [`Self::has_total_windows`] alone still
    /// observes the wider unspecialized input bounds. When that check does not suffice, this function tightens the
    /// leading `grid_extents.len()` inputs with the coordinate bounds implied by `grid_extents` and propagates
    /// inclusive extent ranges forward through total dimension instructions (i.e., instructions whose operations have
    /// no runtime assertion effects). A grid with a zero extent evaluates no windows and therefore passes whenever
    /// `grid_extents` does not exceed the mapping input count and `array_shape` has matching rank and finite extents
    /// within [`MAX_DIMENSION_EXTENT`].
    pub(crate) fn has_total_windows_for_grid(&self, grid_extents: &[Dimension], array_shape: &Shape) -> bool {
        if self.has_total_windows(array_shape) {
            return true;
        }

        if grid_extents.len() > self.program.input_ids().len() || array_shape.rank() != self.block_shape.len() {
            return false;
        }

        if array_shape.dimensions().iter().any(|extent| {
            let maximum = match extent {
                Dimension::Static(extent) => Some(*extent),
                Dimension::Dynamic(variable) => variable.bounds().upper().and_then(|upper| upper.checked_sub(1)),
            };
            maximum.is_none_or(|maximum| maximum > MAX_DIMENSION_EXTENT)
        }) {
            return false;
        }

        let mut grid_maximums = Vec::with_capacity(grid_extents.len());
        for extent in grid_extents {
            let maximum_extent = match extent {
                Dimension::Static(extent) => Some(*extent),
                Dimension::Dynamic(variable) => variable.bounds().upper().and_then(|upper| upper.checked_sub(1)),
            };

            if maximum_extent == Some(0) {
                return true;
            }

            grid_maximums.push(maximum_extent.map(|extent| (extent - 1).min(MAX_DIMENSION_EXTENT)));
        }

        let mut ranges = vec![None; self.program.atoms().len()];
        for (index, atom) in self.program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                ranges[index] = Some((value.extent(), value.extent()));
            }
        }

        for (axis, &input) in self.program.input_ids().iter().enumerate() {
            let ArrayIrType::Dimension(input_type) = self.program.atoms()[input.index()].r#type().into_owned() else {
                unreachable!("validated mapping inputs are dimensions");
            };

            let lower = input_type.bounds().lower();
            let maximum = match (input_type.maximum_extent(), grid_maximums.get(axis).copied().flatten()) {
                (Some(declared), Some(grid)) => Some(declared.min(grid)),
                (Some(declared), None) => Some(declared),
                (None, Some(grid)) => Some(grid),
                (None, None) => None,
            };

            if let Some(maximum) = maximum
                && lower <= maximum
            {
                ranges[input.index()] = Some((lower, maximum));
            }
        }

        for instruction in self.program.instructions() {
            let effects = instruction.operation().effects();
            if !effects.classes().is_empty() || effects.has_reference_effects() || instruction.outputs().len() != 1 {
                continue;
            }

            let output = instruction.outputs()[0].index();
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else {
                unreachable!("validated mapping instructions are dimension operations");
            };

            let inferred = match operation {
                DimensionOperation::Constant(constant) => {
                    let extent = constant.value().extent();
                    Some((extent, extent))
                }
                _ => {
                    let [left, right] = instruction.inputs() else { continue };
                    ranges[left.index()].zip(ranges[right.index()]).and_then(
                        |((left_lower, left_maximum), (right_lower, right_maximum))| match operation {
                            DimensionOperation::Constant(_) => unreachable!(),
                            DimensionOperation::Max(_) => {
                                Some((left_lower.max(right_lower), left_maximum.max(right_maximum)))
                            }
                            DimensionOperation::Min(_) => {
                                Some((left_lower.min(right_lower), left_maximum.min(right_maximum)))
                            }
                            DimensionOperation::Add(_) => {
                                let lower = left_lower.checked_add(right_lower)?;
                                let maximum = left_maximum.checked_add(right_maximum)?;
                                (maximum <= MAX_DIMENSION_EXTENT).then_some((lower, maximum))
                            }
                            DimensionOperation::Sub(_) => (left_maximum >= right_lower)
                                .then(|| (left_lower.saturating_sub(right_maximum), left_maximum - right_lower)),
                            DimensionOperation::SaturatingSub(_) => Some((
                                left_lower.saturating_sub(right_maximum),
                                left_maximum.saturating_sub(right_lower),
                            )),
                            DimensionOperation::Mul(_) => {
                                let lower = left_lower.checked_mul(right_lower)?;
                                let maximum = left_maximum.checked_mul(right_maximum)?;
                                (maximum <= MAX_DIMENSION_EXTENT).then_some((lower, maximum))
                            }
                            DimensionOperation::Div(_) => (right_maximum > 0)
                                .then(|| (left_lower / right_maximum, left_maximum / right_lower.max(1))),
                            DimensionOperation::Rem(_) => {
                                if right_maximum == 0 {
                                    None
                                } else if right_lower > 0 && (left == right || left_maximum == 0 || right_maximum == 1)
                                {
                                    Some((0, 0))
                                } else if left_lower == left_maximum && right_lower == right_maximum {
                                    let remainder = left_lower % right_lower;
                                    Some((remainder, remainder))
                                } else {
                                    Some((0, left_maximum.min(right_maximum - 1)))
                                }
                            }
                            DimensionOperation::Pow(_) => {
                                let lower = if right_maximum == 0 {
                                    1
                                } else if left_lower == 0 {
                                    0
                                } else if left_lower == 1 {
                                    1
                                } else {
                                    left_lower.checked_pow(u32::try_from(right_lower).ok()?)?
                                };
                                let maximum = if right_maximum == 0 || left_maximum == 1 {
                                    1
                                } else if left_maximum == 0 {
                                    usize::from(right_lower == 0)
                                } else {
                                    left_maximum.checked_pow(u32::try_from(right_maximum).ok()?)?
                                };
                                (maximum <= MAX_DIMENSION_EXTENT).then_some((lower, maximum))
                            }
                        },
                    )
                }
            };

            if let Some((lower, maximum)) = inferred {
                let ArrayIrType::Dimension(output_type) = self.program.atoms()[output].r#type().into_owned() else {
                    unreachable!("validated mapping atoms are dimensions");
                };

                let lower = lower.max(output_type.bounds().lower());
                let maximum = match output_type.maximum_extent() {
                    Some(declared) => maximum.min(declared),
                    None => maximum,
                };

                if lower <= maximum {
                    ranges[output] = Some((lower, maximum));
                }
            }
        }

        self.program.output_ids().iter().zip(&self.block_shape).zip(array_shape.dimensions()).all(
            |((&output, &size), extent)| {
                let minimum = match extent {
                    Dimension::Static(extent) => *extent,
                    Dimension::Dynamic(variable) => variable.bounds().lower(),
                };
                ranges[output.index()].and_then(|(_, start_maximum)| start_maximum.checked_add(size)).is_some_and(
                    |limit| {
                        limit <= MAX_DIMENSION_EXTENT
                            && (self.boundary_policy == BoundaryPolicy::Masked || limit <= minimum)
                    },
                )
            },
        )
    }

    /// Validates the number of starts and the block extents before constructing a mapping or computing starts from
    /// block indices.
    pub(crate) fn validate_block_shape(block_shape: &[usize], output_count: usize) -> Result<(), BlockMappingError> {
        if output_count != block_shape.len() {
            return Err(BlockMappingError::OutputCountMismatch { expected: block_shape.len(), actual: output_count });
        }

        for (axis, &extent) in block_shape.iter().enumerate() {
            DimensionValue::constant(extent)
                .map_err(|source| BlockMappingError::InvalidBlockExtent { axis, source })?;
        }

        Ok(())
    }

    /// Encodes the semantic key of the program of this [`BlockMapping`] using `encoder`, together with its block shape
    /// and boundary policy.
    #[inline]
    pub(crate) fn encode_key(
        &self,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<
        (ProgramKey<ArrayIrValue<Array>, ArrayIrOperation<Array>>, Vec<usize>, BoundaryPolicy),
        SerializationError,
    > {
        Ok((self.program.encode_semantic_key(encoder)?, self.block_shape.clone(), self.boundary_policy))
    }

    /// Encodes this [`BlockMapping`] into its serialized program, block shape, and boundary policy using `encoder`.
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<
        (SerializedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>>, Vec<usize>, BoundaryPolicy),
        SerializationError,
    > {
        let program = self.program.encode(encoder)?;
        encoder.reserve_records(self.block_shape.len())?;
        Ok((program, self.block_shape.clone(), self.boundary_policy))
    }

    /// Reconstructs and validates a [`BlockMapping`] from its serialized `program`, `block_shape`, and
    /// `boundary_policy` using `decoder`.
    pub(crate) fn decode(
        program: SerializedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>>,
        block_shape: Vec<usize>,
        boundary_policy: BoundaryPolicy,
        decoder: &SerializationDecoder,
    ) -> Result<Self, KernelSerializationError> {
        decoder.reserve_records(block_shape.len())?;
        let program = Program::<ArrayIrValue<Array>, ArrayIrOperation<Array>, _, _>::decode(program, decoder)?;
        Ok(Self::new(program, block_shape, boundary_policy).map_err(KernelError::from)?)
    }
}

impl PartialEq for BlockMapping {
    fn eq(&self, other: &Self) -> bool {
        // Compare programs by `RegionContentIdentity` because `FlatProgram` does not implement structural equality and
        // every construction that changes the contents of a program mints a fresh identity while clones retain it.
        self.program.entry_region().content_identity() == other.program.entry_region().content_identity()
            && self.block_shape == other.block_shape
            && self.boundary_policy == other.boundary_policy
    }
}

impl Eq for BlockMapping {}

impl Hash for BlockMapping {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.program.entry_region().content_identity().hash(state);
        self.block_shape.hash(state);
        self.boundary_policy.hash(state);
    }
}

/// Evaluated block starts and their valid full array intersection. No storage or reference handle is owned here.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockWindow {
    /// Original element starts before intersecting with the full array bounds.
    starts: Vec<usize>,

    /// Canonical unit stride slice containing only valid full array coordinates.
    valid_transform: ArrayReferenceTransform,

    /// Whether explicit masks are required before using the full logical block.
    requires_mask: bool,
}

impl BlockWindow {
    /// Returns the original starts used with the mapping's logical block shape to construct masks.
    #[inline]
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// Returns the canonical transform that selects the valid intersection, which may be empty.
    #[inline]
    pub fn valid_transform(&self) -> &ArrayReferenceTransform {
        &self.valid_transform
    }

    /// Returns the unit stride slice along each axis of the valid intersection with the full array.
    #[inline]
    pub fn valid_axes(&self) -> &[ArraySliceAxis] {
        let ArrayReferenceTransform::Slice { axes } = &self.valid_transform else {
            unreachable!("block windows contain canonical slices");
        };
        axes
    }

    /// Returns the extents of the valid intersection with the full array along each axis.
    #[inline]
    pub fn valid_shape(&self) -> Vec<usize> {
        self.valid_axes().iter().map(|axis| axis.size()).collect()
    }

    /// Returns whether the original logical window extends beyond the full array.
    #[inline]
    pub fn requires_mask(&self) -> bool {
        self.requires_mask
    }

    /// Compares valid coordinates of windows on the same full array. Empty intersections are disjoint, identical
    /// non-empty intersections are the same, and partially intersecting windows may overlap. Different ranks are
    /// conservatively reported as possibly overlapping, and root identity remains the responsibility of the caller.
    pub fn overlap(&self, other: &Self) -> ReferenceViewOverlap {
        let (left, right) = (self.valid_axes(), other.valid_axes());
        if left.iter().chain(right).any(|axis| axis.size() == 0) {
            return ReferenceViewOverlap::Disjoint;
        }

        if left.len() != right.len() {
            return ReferenceViewOverlap::MayOverlap;
        }

        if left.iter().zip(right).any(|(left, right)| {
            left.start() + left.size() <= right.start() || right.start() + right.size() <= left.start()
        }) {
            return ReferenceViewOverlap::Disjoint;
        }

        if left == right { ReferenceViewOverlap::Same } else { ReferenceViewOverlap::MayOverlap }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::error::Error as _;
    use std::hash::DefaultHasher;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::programs::serialization::MAXIMUM_SERIALIZED_RECORDS;
    use ryft_core::{
        ArrayType, CONDITION_OPERATION_NAME, ConditionOperation, ConstantOperation, DataType, DimensionBounds,
        DimensionType, DimensionVariable, EffectClass, EffectClasses, ParameterError, Provenance, ProvenanceScope,
        ReferenceType, RegionId, SaturatingSubOperation, SerializedDimensionVariable, ZERO_OPERATION_NAME,
        ZeroOperation,
    };

    use super::*;

    /// Builds an identity mapping over dimensions with independently bounded coordinate inputs.
    fn identity_program(rank: usize) -> FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> {
        let mut builder = ProgramBuilder::new();
        let outputs = (0..rank)
            .map(|axis| {
                builder.add_input(
                    DimensionType::new(format!("axis_{axis}"), DimensionBounds::non_negative(None).unwrap()).into(),
                )
            })
            .collect();
        builder.build(outputs, vec![Placeholder; rank], vec![Placeholder; rank]).unwrap()
    }

    /// Binds extents to the mapping's canonical input identities.
    fn inputs(mapping: &BlockMapping, extents: &[usize]) -> Vec<DimensionValue> {
        mapping
            .program()
            .input_types()
            .into_owned()
            .into_iter()
            .zip(extents)
            .map(|(r#type, &extent)| {
                let ArrayIrType::Dimension(r#type) = r#type else { unreachable!() };
                DimensionValue::new(r#type, extent).unwrap()
            })
            .collect()
    }

    #[test]
    fn test_block_mapping_error() {
        let type_error = TypeError::invalid("invalid mapping");
        let program_error = BlockMappingError::from(ProgramError::from(type_error));
        assert_eq!(program_error.to_string(), "invalid mapping");
        assert!(program_error.source().is_none());
        assert!(!format!("{program_error:?}").is_empty());

        let r#type = ArrayIrType::Array(ArrayType::scalar(DataType::I32));
        assert_eq!(
            BlockMappingError::NonDimensionAtom { atom: AtomId::new(1), r#type }.to_string(),
            "block mapping atom `%1` must be a dimension, but has type `i32[]`",
        );

        let instruction = InstructionId::new(RegionId::new(1), 2);
        assert_eq!(
            BlockMappingError::UnsupportedOperation { instruction, operation: ZERO_OPERATION_NAME }.to_string(),
            format!(
                "block mapping instruction ^1[2] applies `{ZERO_OPERATION_NAME}`, which is not a supported straight-line \
                 dimension operation",
            ),
        );
        assert_eq!(
            BlockMappingError::OutputCountMismatch { expected: 2, actual: 1 }.to_string(),
            "block mapping output count 1 differs from block rank 2",
        );
        assert_eq!(
            BlockMappingError::RankMismatch { block_rank: 1, array_rank: 2 }.to_string(),
            "block shape has rank 1 but the array has rank 2",
        );
        assert_eq!(
            BlockMappingError::TooManySpecializationValues { input_count: 1, value_count: 2 }.to_string(),
            "block mapping specialization value count 2 exceeds the mapping input count 1",
        );
        assert_eq!(
            BlockMappingError::SharedSpecializationIdentity { bound_input: 2, remaining_input: 1 }.to_string(),
            "block mapping input 2 shares a dimension identity with remaining input 1",
        );

        let source = DimensionError::ExtentExceedsBackendWidth { value: 5, maximum: 4 };
        let block = BlockMappingError::InvalidBlockExtent { axis: 0, source: source.clone() };
        assert_eq!(block.to_string(), "invalid block extent on axis 0: dimension extent 5 exceeds backend maximum 4");
        assert_eq!(block.source().and_then(|error| error.downcast_ref::<DimensionError>()), Some(&source));

        let array = BlockMappingError::InvalidArrayExtent { axis: 1, source: source.clone() };
        assert_eq!(array.to_string(), "invalid array extent on axis 1: dimension extent 5 exceeds backend maximum 4");
        assert_eq!(array.source().and_then(|error| error.downcast_ref::<DimensionError>()), Some(&source));

        assert_eq!(
            BlockMappingError::WindowLimitOverflow { axis: 1, start: MAX_DIMENSION_EXTENT, block_extent: 4 }
                .to_string(),
            format!(
                "window start {MAX_DIMENSION_EXTENT} plus block extent 4 exceeds the maximum dimension extent \
                 {MAX_DIMENSION_EXTENT} on array axis 1",
            ),
        );
        let out_of_bounds = BlockMappingError::OutOfBounds { axis: 0, start: 8, limit: 12, extent: 10 };
        assert_eq!(out_of_bounds.to_string(), "block window `8..12` extends beyond extent 10 on array axis 0");

        let entries = HashMap::from([(out_of_bounds.clone(), "out_of_bounds")]);
        assert_eq!(entries.get(&out_of_bounds), Some(&"out_of_bounds"));
        assert_eq!(entries.get(&program_error), None);
    }

    #[test]
    fn test_boundary_policy() {
        assert_eq!(BoundaryPolicy::default(), BoundaryPolicy::InBounds);
        assert_eq!(BoundaryPolicy::InBounds.to_string(), "in_bounds");
        assert_eq!(BoundaryPolicy::Masked.to_string(), "masked");
        assert_eq!(format!("{:?}", BoundaryPolicy::InBounds), "InBounds");
        assert_eq!(format!("{:?}", BoundaryPolicy::Masked), "Masked");
        assert_eq!(BoundaryPolicy::InBounds, BoundaryPolicy::InBounds);
        assert_ne!(BoundaryPolicy::InBounds, BoundaryPolicy::Masked);
        assert!(BoundaryPolicy::InBounds < BoundaryPolicy::Masked);

        let entries = HashMap::from([(BoundaryPolicy::InBounds, 0), (BoundaryPolicy::Masked, 1)]);
        assert_eq!(entries.get(&BoundaryPolicy::InBounds), Some(&0));
        assert_eq!(entries.get(&BoundaryPolicy::Masked), Some(&1));

        for (policy, json) in [(BoundaryPolicy::InBounds, r#""InBounds""#), (BoundaryPolicy::Masked, r#""Masked""#)] {
            let encoded = serde_json::to_string(&policy).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<BoundaryPolicy>(&encoded).unwrap(), policy);
        }
    }

    #[test]
    fn test_boundary_policy_window_axis() {
        assert_eq!(BoundaryPolicy::InBounds.window_axis(0, 2, 4, 10), Ok(ArraySliceAxis::new(2, 4, 1)));
        assert_eq!(BoundaryPolicy::Masked.window_axis(0, 2, 4, 10), Ok(ArraySliceAxis::new(2, 4, 1)));

        // Windows crossing or starting past the array boundary fail under `InBounds` and clip under `Masked`.
        assert_eq!(
            BoundaryPolicy::InBounds.window_axis(1, 8, 4, 10),
            Err(BlockMappingError::OutOfBounds { axis: 1, start: 8, limit: 12, extent: 10 }),
        );
        assert_eq!(BoundaryPolicy::Masked.window_axis(1, 8, 4, 10), Ok(ArraySliceAxis::new(8, 2, 1)));
        assert_eq!(BoundaryPolicy::Masked.window_axis(1, 12, 4, 10), Ok(ArraySliceAxis::new(10, 0, 1)));

        // Empty windows at the array end are in bounds, whereas empty windows beyond it require `Masked`.
        assert_eq!(BoundaryPolicy::InBounds.window_axis(0, 4, 0, 4), Ok(ArraySliceAxis::new(4, 0, 1)));
        assert_eq!(
            BoundaryPolicy::InBounds.window_axis(0, 5, 0, 4),
            Err(BlockMappingError::OutOfBounds { axis: 0, start: 5, limit: 5, extent: 4 }),
        );
        assert_eq!(BoundaryPolicy::Masked.window_axis(0, 5, 0, 4), Ok(ArraySliceAxis::new(4, 0, 1)));

        // Invalid array extents and window limits exceeding `MAX_DIMENSION_EXTENT` or `usize::MAX` fail under both.
        for policy in [BoundaryPolicy::InBounds, BoundaryPolicy::Masked] {
            if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
                assert_eq!(
                    policy.window_axis(0, 0, 1, value),
                    Err(BlockMappingError::InvalidArrayExtent {
                        axis: 0,
                        source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                    }),
                );
            }
            assert_eq!(
                policy.window_axis(1, MAX_DIMENSION_EXTENT, 1, MAX_DIMENSION_EXTENT),
                Err(BlockMappingError::WindowLimitOverflow { axis: 1, start: MAX_DIMENSION_EXTENT, block_extent: 1 }),
            );
            assert_eq!(
                policy.window_axis(1, usize::MAX, 1, MAX_DIMENSION_EXTENT),
                Err(BlockMappingError::WindowLimitOverflow { axis: 1, start: usize::MAX, block_extent: 1 }),
            );
        }
    }

    #[test]
    fn test_block_mapping_new() {
        let mapping = BlockMapping::new(identity_program(2), vec![4, 8], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.program().output_types().len(), 2);
        assert_eq!(mapping.block_shape(), &[4, 8]);
        assert_eq!(mapping.rank(), 2);
        assert_eq!(mapping.boundary_policy(), BoundaryPolicy::InBounds);
        assert_eq!(
            format!("{mapping:?}"),
            format!(
                "BlockMapping {{ program: {:?}, block_shape: [4, 8], boundary_policy: InBounds }}",
                mapping.program(),
            ),
        );

        // Rank-0 mappings, zero-extent blocks, and straight-line dimension operations with runtime requirements are
        // admitted.
        assert_eq!(BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap().rank(), 0);
        assert_eq!(
            BlockMapping::new(identity_program(1), vec![0], BoundaryPolicy::Masked).unwrap().block_shape(),
            &[0],
        );

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dividend_type = DimensionType::new("dividend", DimensionBounds::non_negative(Some(8)).unwrap());
        let divisor_type = DimensionType::new("divisor", DimensionBounds::non_negative(Some(4)).unwrap());
        let dividend = builder.add_input(dividend_type.clone().into());
        let divisor = builder.add_input(divisor_type.clone().into());
        let quotient = builder
            .add_instruction(
                DimensionDivOperation::new(&dividend_type, &divisor_type).unwrap(),
                vec![],
                vec![dividend, divisor],
                None,
            )
            .unwrap()[0];
        let guarded = BlockMapping::new(
            builder.build(vec![quotient], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(guarded.program().effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_block_mapping_new_rejects_shape_errors() {
        assert_eq!(
            BlockMapping::new(identity_program(1), vec![4, 8], BoundaryPolicy::InBounds),
            Err(BlockMappingError::OutputCountMismatch { expected: 2, actual: 1 }),
        );
        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                BlockMapping::new(identity_program(1), vec![value], BoundaryPolicy::InBounds),
                Err(BlockMappingError::InvalidBlockExtent {
                    axis: 0,
                    source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                }),
            );
        }
    }

    #[test]
    fn test_block_mapping_new_rejects_non_dimension_atoms() {
        let array_type = ArrayType::scalar(DataType::I32);
        for r#type in [ArrayIrType::Array(array_type.clone()), ReferenceType::new(array_type).into()] {
            let mut builder = ProgramBuilder::new();
            let output = builder.add_input(DimensionType::new("start", DimensionBounds::unbounded()).into());
            let atom = builder.add_input(r#type.clone());
            let program = builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap();
            assert_eq!(
                BlockMapping::new(program, vec![1], BoundaryPolicy::InBounds),
                Err(BlockMappingError::NonDimensionAtom { atom, r#type }),
            );
        }

        // Unused non-dimension constant atoms are also rejected.
        let mut builder = ProgramBuilder::new();
        let output = builder.add_input(DimensionType::new("start", DimensionBounds::unbounded()).into());
        let constant = ArrayIrValue::Array(Array::scalar(7i32).unwrap());
        let expected_type = constant.r#type().into_owned();
        let atom = builder.add_constant(constant);
        let program = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            BlockMapping::new(program, vec![1], BoundaryPolicy::InBounds),
            Err(BlockMappingError::NonDimensionAtom { atom, r#type: expected_type }),
        );
    }

    #[test]
    fn test_block_mapping_new_rejects_unsupported_operations() {
        // Unused array instructions are rejected.
        let mut builder = ProgramBuilder::new();
        let output = builder
            .add_instruction(ConstantOperation::new(DimensionValue::constant(0).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        builder
            .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::I32)), Vec::new(), Vec::new(), None)
            .unwrap();
        let program = builder.build(vec![output], Vec::new(), vec![Placeholder]).unwrap();
        let instruction = InstructionId::new(program.entry_region_ref().id(), 1);
        assert_eq!(
            BlockMapping::new(program, vec![1], BoundaryPolicy::Masked),
            Err(BlockMappingError::UnsupportedOperation { instruction, operation: ZERO_OPERATION_NAME }),
        );

        // Region-carrying control flow returning a dimension is also rejected.
        let branch: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> = {
            let mut builder = ProgramBuilder::new();
            let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            builder.build(vec![zero], Vec::new(), vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let true_region = builder.import_region(branch.entry_region_ref());
        let false_region = builder.import_region(branch.entry_region_ref());
        let output = builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate],
                None,
            )
            .unwrap()[0];
        let program = builder.build(vec![output], vec![], vec![Placeholder]).unwrap();
        let instruction = InstructionId::new(program.entry_region_ref().id(), 0);
        assert_eq!(
            BlockMapping::new(program, vec![1], BoundaryPolicy::InBounds),
            Err(BlockMappingError::UnsupportedOperation { instruction, operation: CONDITION_OPERATION_NAME }),
        );
    }

    #[test]
    fn test_block_mapping_with_block_shape() {
        let program = identity_program(2);
        let mapping = BlockMapping::new(program.clone(), vec![4, 8], BoundaryPolicy::Masked).unwrap();
        let updated = mapping.clone().with_block_shape(vec![2, 16]).unwrap();
        assert_eq!(updated, BlockMapping::new(program, vec![2, 16], BoundaryPolicy::Masked).unwrap());
        assert_eq!(updated.block_shape(), &[2, 16]);
        assert_eq!(updated.boundary_policy(), BoundaryPolicy::Masked);
        assert_eq!(
            mapping.clone().with_block_shape(vec![4]),
            Err(BlockMappingError::OutputCountMismatch { expected: 1, actual: 2 }),
        );
        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                mapping.with_block_shape(vec![4, value]),
                Err(BlockMappingError::InvalidBlockExtent {
                    axis: 1,
                    source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                }),
            );
        }
    }

    #[test]
    fn test_block_mapping_with_boundary_policy() {
        let program = identity_program(2);
        let mapping = BlockMapping::new(program.clone(), vec![4, 8], BoundaryPolicy::InBounds).unwrap();
        let masked = mapping.clone().with_boundary_policy(BoundaryPolicy::Masked);
        assert_eq!(masked, BlockMapping::new(program, vec![4, 8], BoundaryPolicy::Masked).unwrap());
        assert_eq!(masked.block_shape(), &[4, 8]);
        assert_eq!(masked.boundary_policy(), BoundaryPolicy::Masked);
        assert_eq!(masked.with_boundary_policy(BoundaryPolicy::InBounds), mapping);
    }

    #[test]
    fn test_block_mapping_program() {
        let program = identity_program(1);
        let input_types = program.input_types().into_owned();
        let output_types = program.output_types().into_owned();
        let mapping = BlockMapping::new(program, vec![4], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.program().input_types(), input_types);
        assert_eq!(mapping.program().output_types(), output_types);
    }

    #[test]
    fn test_block_mapping_block_shape() {
        let mapping = BlockMapping::new(identity_program(2), vec![0, 4], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.block_shape(), &[0, 4]);
    }

    #[test]
    fn test_block_mapping_rank() {
        assert_eq!(BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap().rank(), 0);
        assert_eq!(BlockMapping::new(identity_program(2), vec![4, 8], BoundaryPolicy::InBounds).unwrap().rank(), 2);
    }

    #[test]
    fn test_block_mapping_boundary_policy() {
        assert_eq!(
            BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap().boundary_policy(),
            BoundaryPolicy::InBounds,
        );
        assert_eq!(
            BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::Masked).unwrap().boundary_policy(),
            BoundaryPolicy::Masked,
        );
    }

    #[test]
    fn test_block_mapping_has_total_windows() {
        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap();
        assert!(scalar.has_total_windows(&Shape::new(vec![])));
        assert!(!scalar.has_total_windows(&Shape::new(vec![Dimension::Static(1)])));

        let build_tiled = |upper: Option<usize>, policy: BoundaryPolicy| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(upper).unwrap());
            let coordinate = builder.add_input(coordinate_type.clone().into());
            let tile = DimensionValue::constant(2).unwrap();
            let operation = DimensionMulOperation::new(&coordinate_type, tile.r#type().as_ref()).unwrap();
            let tile = builder.add_constant(ArrayIrValue::Dimension(tile));
            let start = builder.add_instruction(operation, vec![], vec![coordinate, tile], None).unwrap()[0];
            BlockMapping::new(
                builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                vec![2],
                policy,
            )
            .unwrap()
        };

        let in_bounds = build_tiled(Some(2), BoundaryPolicy::InBounds);
        assert!(in_bounds.has_total_windows(&Shape::new(vec![Dimension::Static(4)])));
        assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Static(3)])));
        assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Static(4), Dimension::Static(4)])));
        if let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Static(extent)])));
        }

        let bounded_extent = DimensionVariable::new("extent", DimensionBounds::new(4, Some(9)).unwrap());
        assert!(in_bounds.has_total_windows(&Shape::new(vec![Dimension::Dynamic(bounded_extent)])));
        let narrow_extent = DimensionVariable::new("extent", DimensionBounds::new(3, Some(9)).unwrap());
        assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Dynamic(narrow_extent)])));
        let unbounded_extent = DimensionVariable::new("extent", DimensionBounds::at_least(4));
        assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Dynamic(unbounded_extent)])));
        if let Some(upper) = MAX_DIMENSION_EXTENT.checked_add(2) {
            let oversized_extent = DimensionVariable::new("extent", DimensionBounds::new(4, Some(upper)).unwrap());
            assert!(!in_bounds.has_total_windows(&Shape::new(vec![Dimension::Dynamic(oversized_extent)])));
        }

        let wider_in_bounds = build_tiled(Some(3), BoundaryPolicy::InBounds);
        assert!(!wider_in_bounds.has_total_windows(&Shape::new(vec![Dimension::Static(4)])));
        let wider_masked = build_tiled(Some(3), BoundaryPolicy::Masked);
        assert!(wider_masked.has_total_windows(&Shape::new(vec![Dimension::Static(4)])));

        // Unbounded starts or finite starts whose window limit exceeds `MAX_DIMENSION_EXTENT` fail even under `Masked`.
        let unbounded_masked = build_tiled(None, BoundaryPolicy::Masked);
        assert!(!unbounded_masked.has_total_windows(&Shape::new(vec![Dimension::Static(4)])));

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let wide_start = builder.add_input(
            DimensionType::new("start", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT)).unwrap()).into(),
        );
        let overflowing_masked = BlockMapping::new(
            builder.build(vec![wide_start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        assert!(!overflowing_masked.has_total_windows(&Shape::new(vec![Dimension::Static(MAX_DIMENSION_EXTENT)])));
    }

    #[test]
    fn test_block_mapping_tiling_axes() {
        let mapping = BlockMapping::new(identity_program(2), vec![1, 1], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.tiling_axes(), Some(vec![Some(0), Some(1)]));
        let mapping = BlockMapping::new(identity_program(2), vec![1, 2], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.tiling_axes(), None);
        let mapping = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.tiling_axes(), Some(vec![]));

        // Both multiplication operand orders and constant zero starts are recognized.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::unbounded());
        let coordinate = builder.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let factor = DimensionValue::constant(4).unwrap();
        let factor_type = factor.r#type().into_owned();
        let factor = builder.add_constant(ArrayIrValue::Dimension(factor));
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&factor_type, &coordinate_type).unwrap(),
                vec![],
                vec![factor, coordinate],
                None,
            )
            .unwrap()[0];
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let program = builder.build(vec![start, zero], vec![Placeholder], vec![Placeholder; 2]).unwrap();
        let mapping = BlockMapping::new(program.clone(), vec![4, 8], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.tiling_axes(), Some(vec![Some(0), None]));
        let mapping = BlockMapping::new(program, vec![2, 8], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping.tiling_axes(), None);

        // Multiple block axes may reference the same mapping input (e.g., diagonal element starts).
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(DimensionType::new("coordinate", DimensionBounds::unbounded()).into());
        let diagonal = BlockMapping::new(
            builder.build(vec![coordinate, coordinate], vec![Placeholder], vec![Placeholder; 2]).unwrap(),
            vec![1, 1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(diagonal.tiling_axes(), Some(vec![Some(0), Some(0)]));
    }

    #[test]
    fn test_block_mapping_tiling_axes_constant_operations_and_zero_blocks() {
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());

        // Dimension constant instructions are recognized both as multiplication factors and as constant zero starts.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let factor_value = DimensionValue::constant(4).unwrap();
        let factor =
            builder.add_instruction(ConstantOperation::new(factor_value.clone()), vec![], vec![], None).unwrap()[0];
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, factor_value.r#type().as_ref()).unwrap(),
                vec![],
                vec![coordinate, factor],
                None,
            )
            .unwrap()[0];
        let zero = builder
            .add_instruction(ConstantOperation::new(DimensionValue::constant(0).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start, zero], vec![Placeholder], vec![Placeholder; 2]).unwrap(),
            vec![4, 8],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(mapping.tiling_axes(), Some(vec![Some(0), None]));

        // Unused dimension constant instructions are still rejected rather than silently ignored.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder
            .add_instruction(ConstantOperation::new(DimensionValue::constant(4).unwrap()), vec![], vec![], None)
            .unwrap();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let dead_constant = BlockMapping::new(
            builder.build(vec![zero], vec![], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(dead_constant.tiling_axes(), None);

        // Multiplying a coordinate by zero on a zero-extent block is not recognized as tiling along that axis, whereas
        // a constant zero start is recognized as an untiled axis.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let zero_value = DimensionValue::constant(0).unwrap();
        let zero_type = zero_value.r#type().into_owned();
        let zero = builder.add_constant(ArrayIrValue::Dimension(zero_value));
        let product = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &zero_type).unwrap(),
                vec![],
                vec![coordinate, zero],
                None,
            )
            .unwrap()[0];
        let zero_mul = BlockMapping::new(
            builder.build(vec![product], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![0],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(zero_mul.tiling_axes(), None);

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder.add_input(coordinate_type.into());
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let constant_zero = BlockMapping::new(
            builder.build(vec![zero], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![0],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(constant_zero.tiling_axes(), Some(vec![None]));
    }

    #[test]
    fn test_block_mapping_tiling_axes_rejects_dead_and_non_tiling_instructions() {
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::unbounded());

        // Dead multiplication instructions are rejected so potential runtime assertions are never skipped.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let factor = DimensionValue::constant(4).unwrap();
        let factor_type = factor.r#type().into_owned();
        let factor = builder.add_constant(ArrayIrValue::Dimension(factor));
        builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &factor_type).unwrap(),
                vec![],
                vec![coordinate, factor],
                None,
            )
            .unwrap();
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let dead_mul = BlockMapping::new(
            builder.build(vec![zero], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(dead_mul.tiling_axes(), None);

        // Non-multiplication arithmetic instructions (e.g., unfolded additions) are rejected.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let zero_value = DimensionValue::constant(0).unwrap();
        let zero_type = zero_value.r#type().into_owned();
        let zero = builder.add_constant(ArrayIrValue::Dimension(zero_value));
        let shifted = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &zero_type).unwrap(),
                vec![],
                vec![coordinate, zero],
                None,
            )
            .unwrap()[0];
        let addition = BlockMapping::new(
            builder.build(vec![shifted], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(addition.tiling_axes(), None);

        // Products of two dynamic inputs without a constant factor are rejected.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let second = builder.add_input(ArrayIrType::Dimension(coordinate_type.clone()));
        let product = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &coordinate_type).unwrap(),
                vec![],
                vec![first, second],
                None,
            )
            .unwrap()[0];
        let dynamic_product = BlockMapping::new(
            builder.build(vec![product], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(dynamic_product.tiling_axes(), None);
    }

    #[test]
    fn test_block_mapping_tiling_axes_after_specialization() {
        // The first start multiplies the coordinate by a prefetched factor and the second is a prefetched block index
        // times the block extent, so neither has a constant input before specialization.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let factor_type = DimensionType::new("factor", DimensionBounds::non_negative(None).unwrap());
        let index_type = DimensionType::new("index", DimensionBounds::non_negative(None).unwrap());
        let block = DimensionValue::constant(4).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let factor = builder.add_input(factor_type.clone().into());
        let index = builder.add_input(index_type.clone().into());
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &factor_type).unwrap(),
                vec![],
                vec![coordinate, factor],
                None,
            )
            .unwrap()[0];
        let operation = DimensionMulOperation::new(&index_type, block.r#type().as_ref()).unwrap();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let block_start = builder.add_instruction(operation, vec![], vec![index, block], None).unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start, block_start], vec![Placeholder; 3], vec![Placeholder; 2]).unwrap(),
            vec![8, 4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(mapping.tiling_axes(), None);

        // A factor equal to the block extent tiles, and a zero block index folds to a constant zero start.
        let values = [8, 0].map(|extent| DimensionValue::constant(extent).unwrap());
        assert_eq!(mapping.specialize(&values).unwrap().tiling_axes(), Some(vec![Some(0), None]));

        // A non-zero block index folds to a non-zero constant start, which the proof does not describe.
        let values = [8, 2].map(|extent| DimensionValue::constant(extent).unwrap());
        assert_eq!(mapping.specialize(&values).unwrap().tiling_axes(), None);
    }

    #[test]
    fn test_block_mapping_evaluate() {
        let mut builder = ProgramBuilder::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let tile_size = DimensionValue::constant(4).unwrap();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let size = builder.add_constant(ArrayIrValue::Dimension(tile_size.clone()));
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, tile_size.r#type().as_ref()).unwrap(),
                Vec::new(),
                vec![coordinate, size],
                None,
            )
            .unwrap()[0];
        let program = builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap();
        let mapping = BlockMapping::new(program, vec![4], BoundaryPolicy::InBounds).unwrap();
        for coordinate in 0..4 {
            let window = mapping.evaluate(&inputs(&mapping, &[coordinate]), &[16]).unwrap();
            assert_eq!(window.starts(), &[coordinate * 4]);
            assert_eq!(
                window.valid_transform(),
                &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(coordinate * 4, 4, 1)] },
            );
            assert!(!window.requires_mask());
        }

        // Rank-0 scalar mappings evaluate to empty start and slice lists without requiring a mask.
        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap();
        let window = scalar.evaluate(&[], &[]).unwrap();
        assert_eq!(window.starts(), &[] as &[usize]);
        assert_eq!(window.valid_transform(), &ArrayReferenceTransform::Slice { axes: vec![] });
        assert!(!window.requires_mask());
    }

    #[test]
    fn test_block_mapping_evaluate_masked_and_zero_extent_windows() {
        let masked = BlockMapping::new(identity_program(1), vec![4], BoundaryPolicy::Masked).unwrap();
        for (start, valid_start, valid_size) in [(8, 8, 2), (10, 10, 0), (12, 10, 0)] {
            let window = masked.evaluate(&inputs(&masked, &[start]), &[10]).unwrap();
            assert_eq!(window.starts(), &[start]);
            assert_eq!(
                window.valid_transform(),
                &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(valid_start, valid_size, 1)] },
            );
            assert!(window.requires_mask());
        }

        let empty_array = masked.evaluate(&inputs(&masked, &[0]), &[0]).unwrap();
        assert_eq!(
            empty_array.valid_transform(),
            &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 0, 1)] },
        );
        assert!(empty_array.requires_mask());

        // Zero-extent blocks at the end of an array are in bounds, whereas starts beyond the end require `Masked`.
        let zero_block = BlockMapping::new(identity_program(1), vec![0], BoundaryPolicy::InBounds).unwrap();
        let at_empty = zero_block.evaluate(&inputs(&zero_block, &[0]), &[0]).unwrap();
        assert_eq!(at_empty.valid_axes(), &[ArraySliceAxis::new(0, 0, 1)]);
        assert!(!at_empty.requires_mask());

        let at_end = zero_block.evaluate(&inputs(&zero_block, &[4]), &[4]).unwrap();
        assert_eq!(at_end.valid_axes(), &[ArraySliceAxis::new(4, 0, 1)]);
        assert!(!at_end.requires_mask());

        let past_end = inputs(&zero_block, &[5]);
        assert_eq!(
            zero_block.evaluate(&past_end, &[4]),
            Err(BlockMappingError::OutOfBounds { axis: 0, start: 5, limit: 5, extent: 4 }),
        );
        let masked_zero = zero_block.with_boundary_policy(BoundaryPolicy::Masked);
        let window = masked_zero.evaluate(&past_end, &[4]).unwrap();
        assert_eq!(window.starts(), &[5]);
        assert_eq!(window.valid_axes(), &[ArraySliceAxis::new(4, 0, 1)]);
        assert!(window.requires_mask());
    }

    #[test]
    fn test_block_mapping_evaluate_rejects_invalid_windows() {
        let mapping = BlockMapping::new(identity_program(2), vec![1, 4], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(
            mapping.evaluate(&inputs(&mapping, &[0, 8]), &[1, 10]),
            Err(BlockMappingError::OutOfBounds { axis: 1, start: 8, limit: 12, extent: 10 }),
        );
        for policy in [BoundaryPolicy::InBounds, BoundaryPolicy::Masked] {
            let mapping = mapping.clone().with_boundary_policy(policy);
            assert_eq!(
                mapping.evaluate(&inputs(&mapping, &[0, MAX_DIMENSION_EXTENT]), &[1, MAX_DIMENSION_EXTENT]),
                Err(BlockMappingError::WindowLimitOverflow { axis: 1, start: MAX_DIMENSION_EXTENT, block_extent: 4 }),
            );
        }
    }

    #[test]
    fn test_block_mapping_evaluate_rejects_invalid_shape_and_inputs() {
        let mapping = BlockMapping::new(identity_program(1), vec![4], BoundaryPolicy::InBounds).unwrap();
        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                mapping.evaluate(&inputs(&mapping, &[0]), &[value]),
                Err(BlockMappingError::InvalidArrayExtent {
                    axis: 0,
                    source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                }),
            );
        }
        assert_eq!(
            mapping.evaluate(&inputs(&mapping, &[0]), &[4, 4]),
            Err(BlockMappingError::RankMismatch { block_rank: 1, array_rank: 2 }),
        );
        assert_eq!(
            mapping.evaluate(&[], &[4]),
            Err(BlockMappingError::Program(ProgramError::Parameter(ParameterError::MismatchedParameterStructures {
                left_structure: "[<Parameter>]".to_owned(),
                right_structure: "[]".to_owned(),
            }))),
        );

        // Declared bounds and shared dimension identities on mapping inputs are enforced during evaluation.
        let variable = DimensionVariable::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(DimensionType::from(variable.clone()).into());
        let second = builder.add_input(DimensionType::from(variable.clone()).into());
        let shared = BlockMapping::new(
            builder.build(vec![first, second], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![1, 1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(
            shared.evaluate(&[DimensionValue::constant(4).unwrap(), DimensionValue::constant(4).unwrap()], &[8, 8]),
            Err(BlockMappingError::Program(ProgramError::from(TypeError::invalid(
                "encountered input type dimension<4> which is incompatible with the region's declared type \
                 dimension<coordinate ∈ [0, 4)>",
            )))),
        );
        assert_eq!(
            shared.evaluate(&[DimensionValue::constant(1).unwrap(), DimensionValue::constant(2).unwrap()], &[8, 8]),
            Err(BlockMappingError::Program(ProgramError::from(TypeError::from(
                DimensionError::InputDimensionMismatch { dimension: "coordinate".to_owned(), expected: 1, actual: 2 },
            )))),
        );
    }

    #[test]
    fn test_block_mapping_evaluate_checked_dimension_arithmetic() {
        let mut builder = ProgramBuilder::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &coordinate_type).unwrap(),
                Vec::new(),
                vec![coordinate, coordinate],
                None,
            )
            .unwrap()[0];
        let program = builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap();
        let mapping = BlockMapping::new(program, vec![1], BoundaryPolicy::Masked).unwrap();
        let error = mapping.evaluate(&inputs(&mapping, &[MAX_DIMENSION_EXTENT]), &[1]).unwrap_err();
        let BlockMappingError::Program(error) = error else { panic!("expected dimension arithmetic error") };
        assert_eq!(
            error.downcast_custom::<DimensionError>(),
            Some(&DimensionError::ArithmeticOverflow {
                message: format!(
                    "dimension arithmetic overflow in `dimension_mul`; got left={MAX_DIMENSION_EXTENT}, \
                     right={MAX_DIMENSION_EXTENT}",
                ),
            }),
        );
    }

    #[test]
    fn test_block_mapping_specialize() {
        let mapping = BlockMapping::new(identity_program(2), vec![1, 1], BoundaryPolicy::InBounds).unwrap();
        let unchanged = mapping.specialize(&[]).unwrap();
        assert_eq!(unchanged.program().input_types(), mapping.program().input_types());
        assert_eq!(unchanged.evaluate(&inputs(&unchanged, &[2, 3]), &[4, 4]).unwrap().starts(), &[2, 3]);

        let specialized = mapping.specialize(&[DimensionValue::constant(3).unwrap()]).unwrap();
        assert_eq!(specialized.program().input_types().len(), 1);
        assert_eq!(specialized.evaluate(&[DimensionValue::constant(2).unwrap()], &[4, 4]).unwrap().starts(), &[2, 3]);

        let fully_specialized = mapping
            .specialize(&[DimensionValue::constant(2).unwrap(), DimensionValue::constant(3).unwrap()])
            .unwrap();
        assert!(fully_specialized.program().input_types().is_empty());
        assert_eq!(fully_specialized.evaluate(&[], &[4, 4]).unwrap().starts(), &[2, 3]);
        assert_eq!(mapping.program().input_types().len(), 2);
    }

    #[test]
    fn test_block_mapping_specialize_checks_bounds_and_identities() {
        let one = DimensionValue::constant(1).unwrap();
        let two = DimensionValue::constant(2).unwrap();
        let four = DimensionValue::constant(4).unwrap();

        let single = BlockMapping::new(identity_program(1), vec![1], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(
            single.specialize(&[one.clone(), two.clone()]),
            Err(BlockMappingError::TooManySpecializationValues { input_count: 1, value_count: 2 }),
        );

        let variable = DimensionVariable::new("offset", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(DimensionType::from(variable.clone()).into());
        let second = builder.add_input(DimensionType::from(variable.clone()).into());
        let shared = BlockMapping::new(
            builder.build(vec![first, second], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![1, 1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(
            shared.specialize(&[one.clone(), two]),
            Err(BlockMappingError::Program(ProgramError::from(TypeError::from(
                DimensionError::InputDimensionMismatch { dimension: "offset".to_owned(), expected: 1, actual: 2 },
            )))),
        );
        assert_eq!(
            shared.specialize(&[four.clone(), four]),
            Err(BlockMappingError::Program(ProgramError::from(TypeError::from(DimensionError::BindingOutOfBounds {
                variable: "offset".to_owned(),
                value: 4,
                bounds: variable.bounds(),
            })))),
        );
        assert_eq!(
            shared.specialize(&[one]),
            Err(BlockMappingError::SharedSpecializationIdentity { bound_input: 1, remaining_input: 0 }),
        );
    }

    #[test]
    fn test_block_mapping_specialize_rebuilds_dimension_operations() {
        // Both products may overflow for an unbounded prefetched dimension, so each requires a runtime assertion.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::non_negative(None).unwrap());
        let block = DimensionValue::constant(4).unwrap();
        let provenance = Provenance::scope(ProvenanceScope::new("tile"), Provenance::unknown());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                Some(provenance.clone()),
            )
            .unwrap()[0];
        let block_type = block.r#type().into_owned();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let block_start = builder
            .add_instruction(
                DimensionMulOperation::new(&prefetch_type, &block_type).unwrap(),
                vec![],
                vec![prefetch, block],
                None,
            )
            .unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start, block_start], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![8, 4],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        assert_eq!(mapping.program().effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));

        // The product of constants folds to a constant start, and the remaining product is rebuilt for its constant
        // factor while preserving instruction provenance, which proves it total.
        let specialized = mapping.specialize(&[DimensionValue::constant(8).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<8> = const 8
                    %2:dimension<coordinate * 8 ∈ [0, 25)> = dimension_mul %0 %1
                    %3:dimension<32> = const 32
                in (%2, %3)"
            },
        );
        assert_eq!(specialized.program().instructions()[0].provenance(), &provenance);
        assert_eq!(specialized.program().effects().classes(), EffectClasses::NONE);
        assert_eq!(
            specialized.evaluate(&inputs(&specialized, &[3]), &[32, 64]).unwrap().starts(),
            mapping.evaluate(&inputs(&mapping, &[3, 8]), &[32, 64]).unwrap().starts(),
        );

        // Every straight-line dimension operation rebuilds from its refined input types when specialized.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let one = builder
            .add_instruction(ConstantOperation::new(DimensionValue::constant(1).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let maximum = builder
            .add_instruction(
                DimensionMaxOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(maximum_type) = builder.atoms()[maximum.index()].r#type().into_owned() else {
            unreachable!()
        };
        let minimum = builder
            .add_instruction(
                DimensionMinOperation::new(&maximum_type, &prefetch_type).unwrap(),
                vec![],
                vec![maximum, prefetch],
                None,
            )
            .unwrap()[0];
        let sum = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(sum_type) = builder.atoms()[sum.index()].r#type().into_owned() else {
            unreachable!()
        };
        let difference = builder
            .add_instruction(
                DimensionSubOperation::new(&sum_type, &prefetch_type).unwrap(),
                vec![],
                vec![sum, prefetch],
                None,
            )
            .unwrap()[0];
        let saturated = builder
            .add_instruction(SaturatingSubOperation::<DimensionType>::new(), vec![], vec![coordinate, one], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(saturated_type) = builder.atoms()[saturated.index()].r#type().into_owned() else {
            unreachable!()
        };
        let quotient = builder
            .add_instruction(
                DimensionDivOperation::new(&sum_type, &prefetch_type).unwrap(),
                vec![],
                vec![sum, prefetch],
                None,
            )
            .unwrap()[0];
        let remainder = builder
            .add_instruction(
                DimensionRemOperation::new(&sum_type, &prefetch_type).unwrap(),
                vec![],
                vec![sum, prefetch],
                None,
            )
            .unwrap()[0];
        let power = builder
            .add_instruction(
                DimensionPowOperation::new(&saturated_type, &prefetch_type).unwrap(),
                vec![],
                vec![saturated, prefetch],
                None,
            )
            .unwrap()[0];
        let operations_mapping = BlockMapping::new(
            builder
                .build(
                    vec![maximum, minimum, difference, quotient, remainder, power],
                    vec![Placeholder; 2],
                    vec![Placeholder; 6],
                )
                .unwrap(),
            vec![1; 6],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(
            operations_mapping.program().effects().classes(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );

        let specialized_operations = operations_mapping.specialize(&[DimensionValue::constant(2).unwrap()]).unwrap();
        assert_eq!(specialized_operations.program().effects().classes(), EffectClasses::NONE);
        assert_eq!(
            specialized_operations.evaluate(&inputs(&specialized_operations, &[3]), &[16; 6]).unwrap().starts(),
            operations_mapping.evaluate(&inputs(&operations_mapping, &[3, 2]), &[16; 6]).unwrap().starts(),
        );
    }

    #[test]
    fn test_block_mapping_specialize_propagates_bounds_through_chains() {
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::non_negative(None).unwrap());
        let factor = DimensionValue::constant(32).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let operation = DimensionMulOperation::new(&coordinate_type, factor.r#type().as_ref()).unwrap();
        let factor = builder.add_constant(ArrayIrValue::Dimension(factor));
        let product = builder.add_instruction(operation, vec![], vec![coordinate, factor], None).unwrap()[0];
        let ArrayIrType::Dimension(product_type) = builder.atoms()[product.index()].r#type().into_owned() else {
            unreachable!()
        };
        let start = builder
            .add_instruction(
                DimensionAddOperation::new(&product_type, &prefetch_type).unwrap(),
                vec![],
                vec![product, prefetch],
                None,
            )
            .unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![32],
            BoundaryPolicy::Masked,
        )
        .unwrap();
        assert_eq!(
            mapping.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)>, %1:dimension<prefetch ∈ [0, ∞)> .
                let %2:dimension<32> = const 32
                    %3:dimension<coordinate * 32 ∈ [0, 97)> = dimension_mul %0 %2
                    %4:dimension<coordinate * 32 + prefetch ∈ [0, 9223372036854775808)> = \
                        dimension_add [requires_runtime_assertion=true] %3 %1
                in (%4)"
            },
        );

        // The sum receives the bounds of the coordinate product shifted by the bound constant.
        let specialized = mapping.specialize(&[DimensionValue::constant(5).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<32> = const 32
                    %2:dimension<coordinate * 32 ∈ [0, 97)> = dimension_mul %0 %1
                    %3:dimension<5> = const 5
                    %4:dimension<coordinate * 32 + 5 ∈ [5, 102)> = dimension_add %2 %3
                in (%4)"
            },
        );
        assert_eq!(specialized.program().effects().classes(), EffectClasses::NONE);
        assert_eq!(specialized.evaluate(&inputs(&specialized, &[3]), &[128]).unwrap().starts(), &[101]);
        assert_eq!(mapping.evaluate(&inputs(&mapping, &[3, 5]), &[128]).unwrap().starts(), &[101]);
    }

    #[test]
    fn test_block_mapping_specialize_folds_identities_and_singletons() {
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::non_negative(None).unwrap());

        // Adding a zero prefetched offset on either side folds to the tile product without materializing a dead zero
        // constant.
        for prefetch_first in [false, true] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate = builder.add_input(coordinate_type.clone().into());
            let prefetch = builder.add_input(prefetch_type.clone().into());
            let factor = DimensionValue::constant(8).unwrap();
            let product_operation = DimensionMulOperation::new(&coordinate_type, factor.r#type().as_ref()).unwrap();
            let factor = builder.add_constant(ArrayIrValue::Dimension(factor));
            let product =
                builder.add_instruction(product_operation, vec![], vec![coordinate, factor], None).unwrap()[0];
            let ArrayIrType::Dimension(product_type) = builder.atoms()[product.index()].r#type().into_owned() else {
                unreachable!()
            };
            let (add_operation, add_inputs) = if prefetch_first {
                (DimensionAddOperation::new(&prefetch_type, &product_type).unwrap(), vec![prefetch, product])
            } else {
                (DimensionAddOperation::new(&product_type, &prefetch_type).unwrap(), vec![product, prefetch])
            };
            let start = builder.add_instruction(add_operation, vec![], add_inputs, None).unwrap()[0];
            let shifted = BlockMapping::new(
                builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
                vec![8],
                BoundaryPolicy::InBounds,
            )
            .unwrap();
            let specialized = shifted.specialize(&[DimensionValue::constant(0).unwrap()]).unwrap();
            assert_eq!(
                specialized.program().to_string(),
                indoc! {"
                    lambda %0:dimension<coordinate ∈ [0, 4)> .
                    let %1:dimension<8> = const 8
                        %2:dimension<coordinate * 8 ∈ [0, 25)> = dimension_mul %0 %1
                    in (%2)"
                },
            );
            assert_eq!(specialized.program().atoms().len(), 3);
            assert_eq!(specialized.tiling_axes(), Some(vec![Some(0)]));
        }

        // Multiplying by a zero prefetched factor folds to a single zero constant start.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                None,
            )
            .unwrap()[0];
        let scaled = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![8],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let specialized = scaled.specialize(&[DimensionValue::constant(0).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<0> = const 0
                in (%1)"
            },
        );
        assert_eq!(specialized.program().atoms().len(), 2);
        assert_eq!(specialized.tiling_axes(), Some(vec![None]));

        // Chained singleton expressions like `min(coordinate, 0) * 4` fold completely with no dead constants.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let clamped = builder
            .add_instruction(
                DimensionMinOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(clamped_type) = builder.atoms()[clamped.index()].r#type().into_owned() else {
            unreachable!()
        };
        let block = DimensionValue::constant(4).unwrap();
        let scale_operation = DimensionMulOperation::new(&clamped_type, block.r#type().as_ref()).unwrap();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let start = builder.add_instruction(scale_operation, vec![], vec![clamped, block], None).unwrap()[0];
        let chained = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let specialized = chained.specialize(&[DimensionValue::constant(0).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<0> = const 0
                in (%1)"
            },
        );
        assert_eq!(specialized.program().atoms().len(), 2);
        assert_eq!(specialized.tiling_axes(), Some(vec![None]));

        // An unfolded instruction whose rebuilt output type is a static singleton also feeds later constant folding.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.into());
        let prefetch = builder.add_input(prefetch_type.into());
        let difference = builder
            .add_instruction(SaturatingSubOperation::<DimensionType>::new(), vec![], vec![coordinate, prefetch], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(difference_type) = builder.atoms()[difference.index()].r#type().into_owned() else {
            unreachable!()
        };
        let block = DimensionValue::constant(4).unwrap();
        let scale_operation = DimensionMulOperation::new(&difference_type, block.r#type().as_ref()).unwrap();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let start = builder.add_instruction(scale_operation, vec![], vec![difference, block], None).unwrap()[0];
        let saturated = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let specialized = saturated.specialize(&[DimensionValue::constant(4).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<4> = const 4
                    %2:dimension<0> = saturating_sub %0 %1
                    %3:dimension<0> = const 0
                in (%3)"
            },
        );
        assert_eq!(specialized.evaluate(&inputs(&specialized, &[3]), &[4]).unwrap().starts(), &[0]);
    }

    #[test]
    fn test_block_mapping_specialize_rejects_failing_arithmetic() {
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::non_negative(None).unwrap());
        let block = DimensionValue::constant(4).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let operation = DimensionMulOperation::new(&prefetch_type, block.r#type().as_ref()).unwrap();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let product = builder.add_instruction(operation, vec![], vec![prefetch, block], None).unwrap()[0];
        let quotient = builder
            .add_instruction(
                DimensionDivOperation::new(&coordinate_type, &prefetch_type).unwrap(),
                vec![],
                vec![coordinate, prefetch],
                None,
            )
            .unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![product, quotient], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![1, 1],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        // Arithmetic over constants reports the error of eager execution.
        assert_eq!(
            mapping.specialize(&[DimensionValue::constant(MAX_DIMENSION_EXTENT).unwrap()]),
            Err(BlockMappingError::Program(ProgramError::from(DimensionError::ArithmeticOverflow {
                message: format!(
                    "dimension arithmetic overflow in `dimension_mul`; got left={MAX_DIMENSION_EXTENT}, right=4",
                ),
            }))),
        );

        // A rebuilt operation rejects a divisor that is zero at every grid point.
        assert_eq!(
            mapping.specialize(&[DimensionValue::constant(0).unwrap()]),
            Err(BlockMappingError::Program(ProgramError::from(DimensionError::RequirementViolation {
                message: "0 > 0 is impossible from declared bounds".to_owned(),
            }))),
        );
    }

    #[test]
    fn test_block_mapping_has_total_windows_for_grid() {
        // Mappings already proved total by `has_total_windows` take the fast path.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let tile = DimensionValue::constant(2).unwrap();
        let operation = DimensionMulOperation::new(&coordinate_type, tile.r#type().as_ref()).unwrap();
        let tile = builder.add_constant(ArrayIrValue::Dimension(tile));
        let start = builder.add_instruction(operation, vec![], vec![coordinate, tile], None).unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert!(mapping.has_total_windows_for_grid(&[Dimension::Static(4)], &Shape::new(vec![Dimension::Static(8)])));

        // Simulates a dynamic grid `count ∈ [0, 4)` specialized to narrower extents while keeping the mapping input
        // type at `[0, 4)`.
        let array_shape = Shape::new(vec![Dimension::Static(4)]);
        assert!(!mapping.has_total_windows(&array_shape));
        assert!(!mapping.has_total_windows_for_grid(&[], &array_shape));
        assert!(!mapping.has_total_windows_for_grid(&[Dimension::Static(3)], &array_shape));
        assert!(mapping.has_total_windows_for_grid(&[Dimension::Static(2)], &array_shape));

        let tightened_grid = DimensionVariable::new("count", DimensionBounds::non_negative(Some(3)).unwrap());
        assert!(mapping.has_total_windows_for_grid(&[Dimension::Dynamic(tightened_grid)], &array_shape));

        // Trailing non-grid inputs keep their declared bounds when finite and remain unproven when unbounded.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let bounded_offset_type = DimensionType::new("offset", DimensionBounds::non_negative(Some(2)).unwrap());
        let bounded_offset = builder.add_input(bounded_offset_type.clone().into());
        let sum = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &bounded_offset_type).unwrap(),
                vec![],
                vec![coordinate, bounded_offset],
                None,
            )
            .unwrap()[0];
        let with_bounded_prefetch = BlockMapping::new(
            builder.build(vec![sum], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert!(!with_bounded_prefetch.has_total_windows(&array_shape));
        assert!(with_bounded_prefetch.has_total_windows_for_grid(&[Dimension::Static(2)], &array_shape));
        assert!(!with_bounded_prefetch.has_total_windows_for_grid(&[Dimension::Static(3)], &array_shape));

        // When unspecialized starts could overflow `MAX_DIMENSION_EXTENT`, tightening the grid proves `Masked` windows
        // even past the array extent while `InBounds` still requires fitting inside the array.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let wide_coordinate = builder.add_input(
            DimensionType::new("coordinate", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT)).unwrap()).into(),
        );
        let wide_in_bounds = BlockMapping::new(
            builder.build(vec![wide_coordinate], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let wide_masked = wide_in_bounds.clone().with_boundary_policy(BoundaryPolicy::Masked);
        assert!(!wide_masked.has_total_windows(&array_shape));
        assert!(!wide_in_bounds.has_total_windows_for_grid(&[Dimension::Static(3)], &array_shape));
        assert!(wide_masked.has_total_windows_for_grid(&[Dimension::Static(3)], &array_shape));

        // Empty static or dynamic grids evaluate no windows, while still validating grid arity and full array shape
        // bounds.
        assert!(mapping.has_total_windows_for_grid(&[Dimension::Static(0)], &array_shape));
        let zero_dynamic = DimensionVariable::new("empty", DimensionBounds::non_negative(Some(1)).unwrap());
        assert!(mapping.has_total_windows_for_grid(&[Dimension::Dynamic(zero_dynamic)], &array_shape));
        assert!(!mapping.has_total_windows_for_grid(&[Dimension::Static(0), Dimension::Static(1)], &array_shape));
        assert!(!mapping.has_total_windows_for_grid(
            &[Dimension::Static(0)],
            &Shape::new(vec![Dimension::Static(4), Dimension::Static(4)]),
        ));
        if let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert!(
                !mapping
                    .has_total_windows_for_grid(&[Dimension::Static(0)], &Shape::new(vec![Dimension::Static(extent)]))
            );
        }
        assert!(!mapping.has_total_windows_for_grid(
            &[Dimension::Static(0)],
            &Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("extent", DimensionBounds::unbounded()))]),
        ));

        // Tightened leading grid bounds propagate across chains of total dimension operations, including singleton and
        // self-remainder folds.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(8)).unwrap());
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let one = builder
            .add_instruction(ConstantOperation::new(DimensionValue::constant(1).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(one_type) = builder.atoms()[one.index()].r#type().into_owned() else {
            unreachable!()
        };
        let two_value = DimensionValue::constant(2).unwrap();
        let two_type = two_value.r#type().into_owned();
        let two = builder.add_constant(ArrayIrValue::Dimension(two_value));
        let three_value = DimensionValue::constant(3).unwrap();
        let three_type = three_value.r#type().into_owned();
        let three = builder.add_constant(ArrayIrValue::Dimension(three_value));

        let sum = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &one_type).unwrap(),
                vec![],
                vec![coordinate, one],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(sum_type) = builder.atoms()[sum.index()].r#type().into_owned() else {
            unreachable!()
        };
        let self_remainder = builder
            .add_instruction(DimensionRemOperation::new(&sum_type, &sum_type).unwrap(), vec![], vec![sum, sum], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(self_remainder_type) = builder.atoms()[self_remainder.index()].r#type().into_owned()
        else {
            unreachable!()
        };
        let difference = builder
            .add_instruction(DimensionSubOperation::new(&sum_type, &one_type).unwrap(), vec![], vec![sum, one], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(difference_type) = builder.atoms()[difference.index()].r#type().into_owned() else {
            unreachable!()
        };
        let power = builder
            .add_instruction(
                DimensionPowOperation::new(&difference_type, &two_type).unwrap(),
                vec![],
                vec![difference, two],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(power_type) = builder.atoms()[power.index()].r#type().into_owned() else {
            unreachable!()
        };
        let quotient = builder
            .add_instruction(
                DimensionDivOperation::new(&power_type, &two_type).unwrap(),
                vec![],
                vec![power, two],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(quotient_type) = builder.atoms()[quotient.index()].r#type().into_owned() else {
            unreachable!()
        };
        let remainder = builder
            .add_instruction(
                DimensionRemOperation::new(&quotient_type, &three_type).unwrap(),
                vec![],
                vec![quotient, three],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(remainder_type) = builder.atoms()[remainder.index()].r#type().into_owned() else {
            unreachable!()
        };
        let shifted_remainder = builder
            .add_instruction(
                DimensionAddOperation::new(&remainder_type, &self_remainder_type).unwrap(),
                vec![],
                vec![remainder, self_remainder],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(shifted_remainder_type) =
            builder.atoms()[shifted_remainder.index()].r#type().into_owned()
        else {
            unreachable!()
        };
        let clamped_low = builder
            .add_instruction(
                DimensionMaxOperation::new(&shifted_remainder_type, &one_type).unwrap(),
                vec![],
                vec![shifted_remainder, one],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(clamped_low_type) = builder.atoms()[clamped_low.index()].r#type().into_owned()
        else {
            unreachable!()
        };
        let clamped = builder
            .add_instruction(
                DimensionMinOperation::new(&clamped_low_type, &two_type).unwrap(),
                vec![],
                vec![clamped_low, two],
                None,
            )
            .unwrap()[0];
        let reduced = builder
            .add_instruction(SaturatingSubOperation::<DimensionType>::new(), vec![], vec![clamped, one], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(reduced_type) = builder.atoms()[reduced.index()].r#type().into_owned() else {
            unreachable!()
        };
        let start = builder
            .add_instruction(
                DimensionMulOperation::new(&reduced_type, &two_type).unwrap(),
                vec![],
                vec![reduced, two],
                None,
            )
            .unwrap()[0];
        let chain = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        // With `coordinate` in `[0, 8)`, `reduced` has declared bounds `[0, 2)` and `start` reaches `2` (i.e., window
        // limit `4`), so an array of extent `2` is unproven until the grid is narrowed to extent `2` (i.e.,
        // coordinates `0` and `1`, where `quotient`, `remainder`, `reduced`, and `start` are all `0`, or extent `1`
        // where singleton remainder propagation applies).
        let small_array = Shape::new(vec![Dimension::Static(2)]);
        assert!(!chain.has_total_windows(&small_array));
        assert!(chain.has_total_windows_for_grid(&[Dimension::Static(1)], &small_array));
        assert!(chain.has_total_windows_for_grid(&[Dimension::Static(2)], &small_array));
        assert!(!chain.has_total_windows_for_grid(&[Dimension::Static(3)], &small_array));

        // Instructions that still require a runtime assertion do not propagate tightened bounds unless the grid is
        // empty and never evaluates a window.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let unbounded_type = DimensionType::new("coordinate", DimensionBounds::unbounded());
        let coordinate = builder.add_input(unbounded_type.clone().into());
        let two = DimensionValue::constant(2).unwrap();
        let operation = DimensionMulOperation::new(&unbounded_type, two.r#type().as_ref()).unwrap();
        let two = builder.add_constant(ArrayIrValue::Dimension(two));
        let start = builder.add_instruction(operation, vec![], vec![coordinate, two], None).unwrap()[0];
        let effectful = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert!(!effectful.has_total_windows_for_grid(&[Dimension::Static(1)], &array_shape));
        assert!(effectful.has_total_windows_for_grid(&[Dimension::Static(0)], &array_shape));
    }

    #[test]
    fn test_block_mapping_validate_block_shape() {
        assert_eq!(BlockMapping::validate_block_shape(&[], 0), Ok(()));
        assert_eq!(BlockMapping::validate_block_shape(&[0, 4, MAX_DIMENSION_EXTENT], 3), Ok(()));
        assert_eq!(
            BlockMapping::validate_block_shape(&[4, 8], 1),
            Err(BlockMappingError::OutputCountMismatch { expected: 2, actual: 1 }),
        );
        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                BlockMapping::validate_block_shape(&[4, value], 2),
                Err(BlockMappingError::InvalidBlockExtent {
                    axis: 1,
                    source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                }),
            );
        }
    }

    #[test]
    fn test_block_mapping_encode_key() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let build_mapping = |name: &str, block_shape: Vec<usize>, boundary_policy: BoundaryPolicy| {
            let variable = DimensionVariable::new(name, bounds);
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let first = builder.add_input(DimensionType::from(variable.clone()).into());
            let second = builder.add_input(DimensionType::from(variable).into());
            BlockMapping::new(
                builder.build(vec![first, second], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
                block_shape,
                boundary_policy,
            )
            .unwrap()
        };

        // Semantic keys strip nominal variable names while preserving shared identities, block shape, and boundary
        // policy.
        let mapping = build_mapping("coordinate", vec![4, 8], BoundaryPolicy::Masked);
        let mut encoder = SemanticKeyEncoder::new();
        let key = mapping.encode_key(&mut encoder).unwrap();
        assert_eq!(key.1, vec![4, 8]);
        assert_eq!(key.2, BoundaryPolicy::Masked);

        let renamed = build_mapping("other_coordinate", vec![4, 8], BoundaryPolicy::Masked);
        let mut renamed_encoder = SemanticKeyEncoder::new();
        assert_eq!(renamed.encode_key(&mut renamed_encoder).unwrap(), key);
        assert_eq!(renamed_encoder.into_variables(), encoder.into_variables());

        let different_shape = build_mapping("coordinate", vec![4, 16], BoundaryPolicy::Masked);
        assert_ne!(different_shape.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);

        let different_policy = build_mapping("coordinate", vec![4, 8], BoundaryPolicy::InBounds);
        assert_ne!(different_policy.encode_key(&mut SemanticKeyEncoder::new()).unwrap(), key);
    }

    #[test]
    fn test_block_mapping_encode() {
        let variable = DimensionVariable::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(DimensionType::from(variable.clone()).into());
        let second = builder.add_input(DimensionType::from(variable).into());
        let mapping = BlockMapping::new(
            builder.build(vec![first, second], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![4, 8],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        let mut encoder = SerializationEncoder::new();
        let (_, block_shape, boundary_policy) = mapping.encode(&mut encoder).unwrap();
        assert_eq!(block_shape, vec![4, 8]);
        assert_eq!(boundary_policy, BoundaryPolicy::Masked);
        assert_eq!(encoder.variables(), &[SerializedDimensionVariable::new("coordinate", 0, Some(4))]);

        // Transport encoding enforces the record count budget across both the program and `block_shape`.
        let mut exhausted = SerializationEncoder::new();
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            mapping.encode(&mut exhausted),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_block_mapping_decode() {
        let variable = DimensionVariable::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate_type = DimensionType::from(variable.clone());
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let shared = builder.add_input(coordinate_type.clone().into());
        let tile = DimensionValue::constant(4).unwrap();
        let operation = DimensionMulOperation::new(&coordinate_type, tile.r#type().as_ref()).unwrap();
        let tile = builder.add_constant(ArrayIrValue::Dimension(tile));
        let start = builder.add_instruction(operation, vec![], vec![coordinate, tile], None).unwrap()[0];
        let mapping = BlockMapping::new(
            builder.build(vec![start, shared], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap(),
            vec![4, 1],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        let mut encoder = SerializationEncoder::new();
        let (program, block_shape, boundary_policy) = mapping.encode(&mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = BlockMapping::decode(program.clone(), block_shape.clone(), boundary_policy, &decoder).unwrap();
        assert_eq!(decoded.program().to_string(), mapping.program().to_string());
        assert_eq!(decoded.program().input_types()[0], decoded.program().input_types()[1]);
        assert_eq!(decoded.block_shape(), &[4, 1]);
        assert_eq!(decoded.boundary_policy(), BoundaryPolicy::Masked);

        // Decoding enforces the record count budget, variable table bounds, and `BlockMapping::new` invariants.
        let exhausted = SerializationDecoder::new(Vec::new());
        exhausted.reserve_records(MAXIMUM_SERIALIZED_RECORDS).unwrap();
        assert_eq!(
            BlockMapping::decode(program.clone(), block_shape, boundary_policy, &exhausted),
            Err(KernelSerializationError::Invalid {
                message: format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"),
            }),
        );

        assert_eq!(
            BlockMapping::decode(program.clone(), vec![4, 1], boundary_policy, &SerializationDecoder::new(Vec::new())),
            Err(KernelSerializationError::Invalid { message: "dimension identity 0 is out of bounds".to_owned() }),
        );

        assert_eq!(
            BlockMapping::decode(program.clone(), vec![4], BoundaryPolicy::Masked, &decoder),
            Err(KernelSerializationError::Kernel(KernelError::Mapping(BlockMappingError::OutputCountMismatch {
                expected: 1,
                actual: 2,
            }))),
        );

        if let Some(value) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                BlockMapping::decode(program, vec![4, value], BoundaryPolicy::Masked, &decoder),
                Err(KernelSerializationError::Kernel(KernelError::Mapping(BlockMappingError::InvalidBlockExtent {
                    axis: 1,
                    source: DimensionError::ExtentExceedsBackendWidth { value, maximum: MAX_DIMENSION_EXTENT },
                }))),
            );
        }

        let mut non_dimension_builder = ProgramBuilder::new();
        let array_output = non_dimension_builder
            .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::I32)), vec![], vec![], None)
            .unwrap()[0];
        let non_dimension_program: FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>> =
            non_dimension_builder.build(vec![array_output], Vec::new(), vec![Placeholder]).unwrap();
        let mut non_dimension_encoder = SerializationEncoder::new();
        let wire_program = non_dimension_program.encode(&mut non_dimension_encoder).unwrap();
        let empty_decoder = SerializationDecoder::new(Vec::new());
        let instruction = InstructionId::new(RegionId::new(0), 0);
        assert_eq!(
            BlockMapping::decode(wire_program, vec![1], BoundaryPolicy::InBounds, &empty_decoder),
            Err(KernelSerializationError::Kernel(KernelError::Mapping(BlockMappingError::UnsupportedOperation {
                instruction,
                operation: ZERO_OPERATION_NAME,
            }))),
        );
    }

    #[test]
    fn test_block_mapping_equality_and_hash() {
        fn hash_of<T: Hash>(value: &T) -> u64 {
            let mut hasher = DefaultHasher::new();
            value.hash(&mut hasher);
            hasher.finish()
        }

        // Clones share the region content identity of the program, so they are equal and hash identically.
        let program = identity_program(1);
        let mapping = BlockMapping::new(program.clone(), vec![4], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping, mapping.clone());
        assert_eq!(hash_of(&mapping), hash_of(&mapping.clone()));
        let same_mapping = BlockMapping::new(program.clone(), vec![4], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(mapping, same_mapping);
        assert_eq!(hash_of(&mapping), hash_of(&same_mapping));

        // A mapping hashes by its program structure, which its interior caches never change.
        #[allow(clippy::mutable_key_type)]
        let mappings = HashMap::from([(mapping.clone(), "mapping")]);
        assert_eq!(mappings.get(&same_mapping), Some(&"mapping"));

        // The block shape and boundary policy participate in equality and hashing.
        let wider_mapping = BlockMapping::new(program.clone(), vec![8], BoundaryPolicy::InBounds).unwrap();
        assert_ne!(mapping, wider_mapping);
        assert_eq!(mappings.get(&wider_mapping), None);

        let masked_mapping = BlockMapping::new(program, vec![4], BoundaryPolicy::Masked).unwrap();
        assert_ne!(mapping, masked_mapping);
        assert_eq!(mappings.get(&masked_mapping), None);

        // Separately constructed programs carry distinct region content identities, so mappings built from them are
        // conservatively unequal even when the programs render identically.
        let first_program = identity_program(0);
        let second_program = identity_program(0);
        assert_eq!(first_program.to_string(), second_program.to_string());
        assert_ne!(
            BlockMapping::new(first_program, vec![], BoundaryPolicy::InBounds).unwrap(),
            BlockMapping::new(second_program, vec![], BoundaryPolicy::InBounds).unwrap(),
        );
    }

    #[test]
    fn test_block_window_starts() {
        let mapping = BlockMapping::new(identity_program(1), vec![4], BoundaryPolicy::Masked).unwrap();
        let window = mapping.evaluate(&inputs(&mapping, &[12]), &[10]).unwrap();
        assert_eq!(window.starts(), &[12]);
        assert_eq!(window.clone(), window);
        assert_eq!(
            format!("{window:?}"),
            "BlockWindow { starts: [12], valid_transform: Slice { axes: [ArraySliceAxis { start: 10, size: 0, \
             stride: 1 }] }, requires_mask: true }",
        );

        let other = mapping.evaluate(&inputs(&mapping, &[0]), &[10]).unwrap();
        assert_ne!(window, other);
        let windows = HashMap::from([(window.clone(), "past_end")]);
        assert_eq!(windows.get(&window), Some(&"past_end"));
        assert_eq!(windows.get(&other), None);
    }

    #[test]
    fn test_block_window_valid_transform() {
        let mapping = BlockMapping::new(identity_program(2), vec![4, 8], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            mapping.evaluate(&inputs(&mapping, &[2, 4]), &[5, 7]).unwrap().valid_transform(),
            &ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 3, 1), ArraySliceAxis::new(4, 3, 1)] },
        );
    }

    #[test]
    fn test_block_window_valid_axes() {
        let mapping = BlockMapping::new(identity_program(2), vec![4, 8], BoundaryPolicy::Masked).unwrap();
        let partial = mapping.evaluate(&inputs(&mapping, &[2, 4]), &[5, 7]).unwrap();
        assert_eq!(partial.valid_axes(), &[ArraySliceAxis::new(2, 3, 1), ArraySliceAxis::new(4, 3, 1)]);

        let in_bounds = mapping.evaluate(&inputs(&mapping, &[0, 0]), &[8, 16]).unwrap();
        assert_eq!(in_bounds.valid_axes(), &[ArraySliceAxis::new(0, 4, 1), ArraySliceAxis::new(0, 8, 1)]);

        let empty = mapping.evaluate(&inputs(&mapping, &[10, 4]), &[5, 7]).unwrap();
        assert_eq!(empty.valid_axes(), &[ArraySliceAxis::new(5, 0, 1), ArraySliceAxis::new(4, 3, 1)]);

        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds)
            .unwrap()
            .evaluate(&[], &[])
            .unwrap();
        assert_eq!(scalar.valid_axes(), &[]);
    }

    #[test]
    fn test_block_window_valid_shape() {
        let mapping = BlockMapping::new(identity_program(2), vec![4, 8], BoundaryPolicy::Masked).unwrap();
        assert_eq!(mapping.evaluate(&inputs(&mapping, &[2, 4]), &[5, 7]).unwrap().valid_shape(), vec![3, 3]);
        assert_eq!(mapping.evaluate(&inputs(&mapping, &[0, 0]), &[8, 16]).unwrap().valid_shape(), vec![4, 8]);
        assert_eq!(mapping.evaluate(&inputs(&mapping, &[10, 4]), &[5, 7]).unwrap().valid_shape(), vec![0, 3]);

        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds)
            .unwrap()
            .evaluate(&[], &[])
            .unwrap();
        assert_eq!(scalar.valid_shape(), Vec::<usize>::new());
    }

    #[test]
    fn test_block_window_requires_mask() {
        let mapping = BlockMapping::new(identity_program(1), vec![4], BoundaryPolicy::Masked).unwrap();
        assert!(!mapping.evaluate(&inputs(&mapping, &[0]), &[4]).unwrap().requires_mask());
        assert!(mapping.evaluate(&inputs(&mapping, &[1]), &[4]).unwrap().requires_mask());
    }

    #[test]
    fn test_block_window_overlap() {
        let mapping = BlockMapping::new(identity_program(2), vec![4, 4], BoundaryPolicy::Masked).unwrap();
        let first = mapping.evaluate(&inputs(&mapping, &[0, 0]), &[8, 8]).unwrap();
        for (starts, expected) in [
            ([0, 0], ReferenceViewOverlap::Same),
            ([4, 0], ReferenceViewOverlap::Disjoint),
            ([0, 4], ReferenceViewOverlap::Disjoint),
            ([2, 0], ReferenceViewOverlap::MayOverlap),
            ([2, 2], ReferenceViewOverlap::MayOverlap),
            ([8, 8], ReferenceViewOverlap::Disjoint),
        ] {
            let other = mapping.evaluate(&inputs(&mapping, &starts), &[8, 8]).unwrap();
            assert_eq!(first.overlap(&other), expected);
            assert_eq!(other.overlap(&first), expected);
        }

        // A strictly contained sub-window overlaps without being equal.
        let sub_window = BlockMapping::new(identity_program(2), vec![2, 2], BoundaryPolicy::InBounds)
            .unwrap()
            .evaluate(&[DimensionValue::constant(1).unwrap(), DimensionValue::constant(1).unwrap()], &[8, 8])
            .unwrap();
        assert_eq!(first.overlap(&sub_window), ReferenceViewOverlap::MayOverlap);
        assert_eq!(sub_window.overlap(&first), ReferenceViewOverlap::MayOverlap);

        // Rank-0 scalars overlap with themselves, empty windows are disjoint from everything, and non-empty windows of
        // different ranks conservatively may overlap.
        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds)
            .unwrap()
            .evaluate(&[], &[])
            .unwrap();
        let empty = mapping.evaluate(&inputs(&mapping, &[8, 8]), &[8, 8]).unwrap();
        assert_eq!(scalar.overlap(&scalar), ReferenceViewOverlap::Same);
        assert_eq!(empty.overlap(&scalar), ReferenceViewOverlap::Disjoint);
        assert_eq!(scalar.overlap(&empty), ReferenceViewOverlap::Disjoint);
        assert_eq!(first.overlap(&scalar), ReferenceViewOverlap::MayOverlap);
        assert_eq!(scalar.overlap(&first), ReferenceViewOverlap::MayOverlap);
    }
}
