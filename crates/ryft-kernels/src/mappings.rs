//! Block mappings, which select the window of a full array that each program of a kernel call accesses.
//!
//! Every [`KernelParameter`](crate::KernelParameter) of a kernel call owns a [`BlockMapping`], which consists of a pure
//! dimension program (i.e., an ordinary Ryft [`FlatProgram`] over dimension values), a static block shape, and a
//! [`BoundaryPolicy`]. The inputs of the program are the grid coordinates of one program followed by the scalar
//! prefetched dimensions of the call, and its outputs are one element start per block axis (i.e., element offsets, not
//! tile numbers). The window of that program starts at those element starts and has the block shape as its extents.
//! Block extents are logical, so they include any coordinates that a masked window must exclude.
//!
//! [`BlockMapping::new`] admits only dimension values and dimension operations without attached regions, including
//! dimension requirements. A mapping therefore contains no arrays, references, or control flow, and it can have no
//! reference or device effect. Its arithmetic is the checked dimension arithmetic of `ryft-core`, so overflow is
//! reported as an error instead of wrapping.
//!
//! # Boundaries and Evaluation
//!
//! A window may extend past the end of its full array (e.g., the last tile of an extent that the block extent does not
//! divide). [`BoundaryPolicy::InBounds`] requires every window to lie within the full array, and
//! [`BoundaryPolicy::Masked`] admits such windows but requires consumers to mask the invalid coordinates before any
//! memory access. [`BlockMapping::evaluate`] interprets a mapping for concrete inputs and a concrete full array shape
//! and returns a [`BlockWindow`], which holds the original element starts, the slice that selects the valid
//! intersection with the full array, and whether the window requires a mask. It rejects an out-of-bounds window under
//! [`BoundaryPolicy::InBounds`], so that policy is checked whenever a window is evaluated rather than proved when the
//! mapping is constructed. [`BlockMapping::has_total_windows`] proves from the bounds of the mapping output types that
//! these checks pass for every binding, which lets a kernel call that cannot fail them declare no assertion of its own.
//! Eager tile loads and stores use the same per-axis validation as mapping evaluation. A window limit beyond
//! [`MAX_DIMENSION_EXTENT`] fails under either policy, even for a fully masked tile. [`BlockWindow::overlap`] compares
//! the valid intersections of two windows.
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
//! describes indexing only, so callers still check concrete bounds, repeated or unused grid axes, coverage, and
//! access policy.
//!
//! Each recognized output identifies a mapping input or a constant zero start. Before prefetch specialization, that
//! input can supply either a grid coordinate or a prefetched value. After specialization, only grid coordinates remain
//! as inputs. Several block axes may use the same input. For example, diagonal element starts `(i, i)` with blocks of
//! one element give `Some(vec![Some(0), Some(0)])`, although the windows cover only the diagonal. The
//! [initialization analysis](crate::initialization) qualifies a parameter without enumerating the grid when its mapping
//! is recognized and each selected grid coordinate occurs once. It also recognizes
//! [mixed-radix tiling](BlockMapping::has_mixed_radix_tiling), where several grid coordinates supply one block index,
//! as in `worker + workers * step`. A read-only parameter can use this tiling even when a grid axis repeats the same
//! windows across batch items. Read-only windows can also group consecutive programs by dividing coordinates by
//! positive constants. Their largest starts still occur at the last point of the grid. Read-only and read-write
//! parameters also qualify when their mapping starts are each affine in at most one input (i.e., built from `Constant`,
//! `Add`, and `Mul` without dead instructions), provided any non-atomic mutations of non-empty windows leave at most
//! one varying grid axis unseparated and that axis is sequential. A varying grid axis is separated when some block axis
//! advances along it by at least its block extent. Otherwise, the analysis evaluates the mapping at every grid point,
//! subject to the `maximum_programs` bound.
//!
//! # Specialization and Identity
//!
//! [`BlockMapping::specialize`] binds the trailing inputs of a mapping (e.g., its scalar prefetched dimensions) to
//! constants and leaves the leading grid coordinates as inputs. It executes arithmetic whose inputs are all constants,
//! folds algebraic identities and singleton outputs, and rebuilds every remaining dimension operation from the types of
//! its actual inputs while materializing constants lazily on demand and simplifying dead pure instructions away, so the
//! specialized mapping has exact bounds, no dead constant atoms or pure instructions, and requires a runtime assertion
//! only where a failure remains possible (e.g., a start `prefetch * 128` becomes a constant start).
//!
//! Two mappings are equal when their programs have the same region content identity and their block shapes and boundary
//! policies agree. Programs do not implement equality, and region content identity lets mappings key caches without
//! comparing program bodies. Every content changing construction mints a new identity and every content preserving copy
//! keeps it, so equality is exact for clones and conservative otherwise. Mappings built from separately constructed but
//! equal programs compare unequal, which affects only caching and never correctness.

use std::fmt::Display;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, SerializedProgram,
};
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArraySliceAxis, Atom, AtomId, Context,
    Dimension, DimensionBounds, DimensionError, DimensionOperation, DimensionRefinements, DimensionType,
    DimensionValue, EagerContext, FlatProgram, InstructionId, MAX_DIMENSION_EXTENT, Operation,
    OperationFoldReplacement, Parameter, Placeholder, Program, ProgramBuilder, ProgramError, ProgramKey,
    ReferenceViewOverlap, SemanticKeyEncoder, Shape, TypeError, Typed, TypedProgram,
};
use ryft_macros::Parameter;

use crate::calls::KernelError;
use crate::grids::Grid;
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

    /// Returns whether every window of `block_extent` elements starting at an extent admitted by `start_type` is valid
    /// under `self` along an array axis of `extent`. Both the largest admitted window limit and the largest admitted
    /// array extent must fit [`MAX_DIMENSION_EXTENT`], and under [`Self::InBounds`] that window limit must also not
    /// exceed the smallest admitted array extent.
    fn has_total_axis_window(self, start_type: &DimensionType, block_extent: usize, extent: &Dimension) -> bool {
        let (minimum, maximum) = match extent {
            Dimension::Static(extent) => (*extent, Some(*extent)),
            Dimension::Dynamic(variable) => {
                (variable.bounds().lower(), variable.bounds().upper().and_then(|upper| upper.checked_sub(1)))
            }
        };

        maximum_admitted_extent(start_type)
            .and_then(|start| start.checked_add(block_extent))
            .is_some_and(|limit| {
                limit <= MAX_DIMENSION_EXTENT
                    && maximum.is_some_and(|maximum| maximum <= MAX_DIMENSION_EXTENT)
                    && (self == Self::Masked || limit <= minimum)
            })
    }

    /// Returns whether the bounds of `start_types` prove every window of `block_shape` valid for `array_shape` under
    /// this policy. The ranks must agree, and every start must have a dimension type.
    pub(crate) fn has_total_windows(
        self,
        start_types: &[ArrayIrType],
        block_shape: &[usize],
        array_shape: &Shape,
    ) -> bool {
        start_types.len() == block_shape.len()
            && block_shape.len() == array_shape.rank()
            && start_types.iter().zip(block_shape).zip(array_shape.dimensions()).all(|((start, &block), extent)| {
                matches!(start, ArrayIrType::Dimension(start) if self.has_total_axis_window(start, block, extent))
            })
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
    /// Returns [`BlockMappingError::OutputCountMismatch`] when the number of outputs differs from the block rank,
    /// [`BlockMappingError::InvalidBlockExtent`] when a block extent exceeds [`MAX_DIMENSION_EXTENT`],
    /// [`BlockMappingError::UnsupportedOperation`] for an instruction that is not a regionless dimension operation,
    /// [`BlockMappingError::NonDimensionAtom`] for an atom that is not a dimension, and [`BlockMappingError::Program`]
    /// when an instruction rejects its inputs or its inferred outputs disagree with the stored atom types.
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

            // `Program::map_operations` can replace an operation without changing its input and output atoms. Check the
            // resulting signature before any tiling proof relies on its arity or bounds.
            let input_types = instruction
                .inputs()
                .iter()
                .map(|input| region.atoms()[input.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            let inferred = instruction.operation().infer_output_types(&input_types, &[]).map_err(ProgramError::from)?;
            let ([expected], [output]) = (inferred.as_slice(), instruction.outputs()) else {
                let actual = instruction.outputs().len();
                return Err(ProgramError::InvalidOutputCount { expected: inferred.len(), actual }.into());
            };

            // Dimension arithmetic assigns a fresh identity on each inference. Region sealing already rules out
            // collisions with earlier definitions except when a result forwards an input identity.
            let stored = region.atoms()[output.index()].r#type();
            let valid = match (expected, stored.as_ref()) {
                (ArrayIrType::Dimension(expected), ArrayIrType::Dimension(actual)) if expected.variable().is_some() => {
                    actual.variable().is_some()
                        && expected.bounds() == actual.bounds()
                        && !input_types.contains(stored.as_ref())
                }
                (expected, actual) => expected == actual,
            };
            if !valid {
                return Err(ProgramError::MalformedProgram(format!(
                    "block mapping instruction {} produces `{}` but its output atom has type `{}`",
                    InstructionId::new(region.id(), index),
                    expected,
                    stored,
                ))
                .into());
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

    /// Returns a mapping that selects a whole array with the extents `shape` for every binding of its inputs,
    /// which have the types `input_types`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::InvalidBlockExtent`] when an extent exceeds [`MAX_DIMENSION_EXTENT`] and
    /// [`BlockMappingError::Program`] if building the mapping program fails.
    pub(crate) fn whole_array(input_types: &[DimensionType], shape: Vec<usize>) -> Result<Self, BlockMappingError> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        for r#type in input_types {
            builder.add_input(r#type.clone().into());
        }

        // All axes share one zero start. A scalar has no axes and needs no constant.
        let rank = shape.len();
        let starts = if rank == 0 {
            vec![]
        } else {
            let zero = DimensionValue::constant(0).map_err(ProgramError::from)?;
            vec![builder.add_constant(ArrayIrValue::Dimension(zero)); rank]
        };

        let program = builder.build(starts, vec![Placeholder; input_types.len()], vec![Placeholder; rank])?;
        Self::new(program, shape, BoundaryPolicy::InBounds)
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
        Self::validate_block_shape(&block_shape, self.rank())?;
        Ok(Self { block_shape, ..self })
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
    /// This covers the checks that follow the mapping program and not failures of the program itself (e.g., a division
    /// by zero), which the effects of the program declare. For example, the whole array windows of
    /// [`KernelParameter::whole_array`](crate::KernelParameter::whole_array) and the tiles `i * 2` of a `[4]` array
    /// over a grid of two programs pass, while the same tiles over a grid of three programs pass only when masked.
    #[inline]
    pub fn has_total_windows(&self, array_shape: &Shape) -> bool {
        self.boundary_policy.has_total_windows(&self.program.output_types(), &self.block_shape, array_shape)
    }

    /// Recognizes separable tiling and returns one entry per block axis. `Some(i)` means that the element start is the
    /// value of mapping input `i` multiplied by the block extent along that axis. The mapping inputs are the grid
    /// coordinates followed by any prefetched values. An entry of [`None`] means that the start is a constant zero. A
    /// positive block extent is required for a varying start, and a unit extent admits the input directly. Constants
    /// may be stored as constant atoms or dimension constant instructions. An unrecognized expression returns [`None`]
    /// for the complete mapping.
    ///
    /// This describes indexing only, so callers still check concrete bounds, repeated or unused grid axes, coverage,
    /// and access policy. Several block axes can use the same mapping input (e.g., `Some(vec![Some(0), Some(0)])` for
    /// the diagonal element starts `(i, i)` with blocks of one element), and kernel qualification enumerates the grid
    /// for such a mapping of a write-only parameter. Every instruction must contribute to a recognized output, so this
    /// proof never skips a dead arithmetic instruction or a runtime dimension requirement that ordinary mapping
    /// evaluation would execute.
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

        let mut used_instructions = vec![false; self.program.instructions().len()];
        let input_indices = self
            .program
            .output_ids()
            .iter()
            .zip(&self.block_shape)
            .map(|(&output, &extent)| {
                if let Some((0, constant_instruction)) = self.constant_extent(output) {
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
                        && let Some((factor_extent, constant_instruction)) = self.constant_extent(factor)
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

    /// Returns the value of a constant atom and the position of the instruction that produces it, if any.
    fn constant_extent(&self, atom: AtomId) -> Option<(usize, Option<usize>)> {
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
    }

    /// Returns the number of consecutive block positions along each array axis for a recognized tiling. The starts
    /// along an axis are multiples of the block extent, starting at zero. For example, four workers visiting three
    /// rounds of complete rows have counts `[12, 1]`, regardless of the row width.
    ///
    /// Use the owning call's grid after specialization. Both [separable](Self::tiling_axes) and
    /// [mixed-radix](Self::has_mixed_radix_tiling) starts are supported. Returns [`None`] for other expressions,
    /// unbound mapping inputs or dynamic grid sizes. Constant zero starts count as one position. A separable axis
    /// indexed by an empty grid axis has zero positions. Unused grid axes repeat the same blocks. The counts bound
    /// each axis independently, so they do not prove coverage or disjointness. The caller must check the final block
    /// against the array shape.
    pub fn tiling_counts(&self, grid: &Grid) -> Option<Vec<usize>> {
        if grid.axes().len() != self.program.input_ids().len() {
            return None;
        }

        if let Some(axes) = self.tiling_axes() {
            let extents = grid.static_extents()?;
            return Some(axes.into_iter().map(|axis| axis.map_or(1, |index| extents[index])).collect());
        }

        let mut counts = Vec::with_capacity(self.block_shape.len());
        self.visit_mixed_radix_tiling(grid, false, |count| counts.push(count)).then_some(counts)
    }

    /// Returns whether every access through this mapping selects a complete aligned block of an array of `shape`.
    /// Checks the last position on every axis of a [recognized tiling](Self::tiling_counts). For any other mapping,
    /// such as one that follows a [snake traversal](crate::KernelContextExtension::snake_tile_indices), each start
    /// must be a multiple of its block extent, and the bounds of the starts over `grid` must keep every block inside
    /// the array.
    ///
    /// The array may extend beyond the last block. Programs may visit the same block, so this does not prove
    /// disjointness or coverage. Use the owning call's specialized grid. Grid axes and blocks must have positive
    /// extents.
    pub fn has_complete_tiles(&self, grid: &Grid, shape: &[usize]) -> bool {
        if shape.len() != self.rank()
            || grid.axes().len() != self.program.input_ids().len()
            || self.block_shape.contains(&0)
            || grid.axes().iter().any(|axis| axis.extent().value().is_none_or(|extent| extent == 0))
        {
            return false;
        }

        if let Some(counts) = self.tiling_counts(grid) {
            return counts
                .iter()
                .zip(&self.block_shape)
                .zip(shape)
                .all(|((&count, &width), &extent)| count <= extent / width);
        }

        let is_aligned = |output: AtomId, width: usize| {
            let is_multiple = |atom| self.constant_extent(atom).is_some_and(|(value, _)| value.is_multiple_of(width));
            width == 1
                || is_multiple(output)
                || self.program.instructions().iter().any(|instruction| {
                    instruction.outputs() == [output]
                        && matches!(instruction.operation(), ArrayIrOperation::Dimension(DimensionOperation::Mul(_)))
                        && instruction.inputs().iter().any(|&factor| is_multiple(factor))
                })
        };

        if self
            .program
            .output_ids()
            .iter()
            .zip(&self.block_shape)
            .any(|(&output, &width)| !is_aligned(output, width))
        {
            return false;
        }

        let extents = grid.axes().iter().map(|axis| axis.extent().clone()).collect::<Vec<_>>();
        let shape = Shape::new(shape.iter().map(|&extent| Dimension::Static(extent)).collect());
        let mapping = self.clone().with_boundary_policy(BoundaryPolicy::InBounds);

        mapping.has_total_windows_for_grid(&extents, &shape)
    }

    /// Proves that the non-empty static `grid` tiles a rectangle of disjoint logical blocks starting at the origin,
    /// combining two or more coordinates into at least one block index. For example, with four workers,
    /// `worker + 4 * step` assigns consecutive blocks to successive workers and then starts the next group.
    ///
    /// Each varying coordinate must occur once across the starts. Within one start the smallest element stride must
    /// equal the block extent. Each successive stride must equal the preceding stride times the corresponding grid
    /// extent. A coordinate `i` of extent `n` may run in reverse as `n - (i + 1)`. The proof accepts sums and products
    /// by positive constants in either order and requires all instructions to contribute. A constant can also be a
    /// quotient of two literal dimensions, e.g., the number of tiles along an axis. Use [`Self::tiling_axes`] for
    /// ordinary single-coordinate tilings.
    ///
    /// Call this with the grid of the owning [kernel call](crate::KernelCallOperation) after specialization. Compilers
    /// can use this proof to rule out overlapping windows across iterations. Qualification must still check the array
    /// bounds, masking policy and coverage of the actual array.
    pub fn has_mixed_radix_tiling(&self, grid: &Grid) -> bool {
        self.visit_mixed_radix_tiling(grid, true, |_| {})
    }

    /// Reports each axis as its digits are checked. Discard every count if a later check fails. Only the disjointness
    /// proof needs every varying grid coordinate to contribute to a start.
    fn visit_mixed_radix_tiling(&self, grid: &Grid, disjoint: bool, mut visit: impl FnMut(usize)) -> bool {
        let Some(extents) = grid.static_extents() else { return false };
        if extents.len() < 2 || extents.len() != self.program.input_ids().len() || extents.contains(&0) {
            return false;
        }

        let mut inputs = vec![None; self.program.atoms().len()];
        for (&input, &extent) in self.program.input_ids().iter().zip(&extents) {
            inputs[input.index()] = Some(extent);
        }

        let mut producers = vec![None; self.program.atoms().len()];
        for instruction in self.program.instructions() {
            let [output] = instruction.outputs() else { return false };
            producers[output.index()] = Some(instruction);
        }

        let literal = |atom: AtomId| match &self.program.atoms()[atom.index()] {
            Atom::Constant(ArrayIrValue::Dimension(value)) => Some(value.extent()),
            _ => None,
        };
        let constant = |atom: AtomId| {
            if let Some(value) = literal(atom) {
                return Some(value);
            }

            let producer = producers[atom.index()]?;
            match producer.operation() {
                ArrayIrOperation::Dimension(DimensionOperation::Constant(value)) => Some(value.value().extent()),
                // A tile count such as `rows / height` can remain a division of two literals in the mapping.
                ArrayIrOperation::Dimension(DimensionOperation::Div(_)) => {
                    let &[rows, height] = producer.inputs() else { return None };
                    literal(rows)?.checked_div(literal(height)?)
                }
                _ => None,
            }
        };

        // Walk each sum backwards, distributing scales. Only constants may be shared. Visiting another expression twice
        // would reuse all its input digits and could leave holes in the rectangle.
        let mut used = vec![false; self.program.atoms().len()];
        let mut mixed = false;

        for (&output, &block) in self.program.output_ids().iter().zip(&self.block_shape) {
            if constant(output) == Some(0) {
                used[output.index()] = true;
                visit(1);
                continue;
            }

            let mut digits = Vec::new();
            let mut stack = vec![(output, 1usize)];
            while let Some((atom, stride)) = stack.pop() {
                if used[atom.index()] {
                    return false;
                }

                used[atom.index()] = true;

                if let Some(extent) = inputs[atom.index()] {
                    digits.push((stride, extent));
                    continue;
                }

                let Some(instruction) = producers[atom.index()] else { return false };
                let &[left, right] = instruction.inputs() else { return false };

                match instruction.operation() {
                    ArrayIrOperation::Dimension(DimensionOperation::Add(_)) => {
                        stack.push((left, stride));
                        stack.push((right, stride));
                    }
                    ArrayIrOperation::Dimension(DimensionOperation::Sub(_)) => {
                        // Reversing a digit preserves its range and stride. The exact extent proves that adding one to
                        // the coordinate fits and that the subtraction cannot underflow.
                        let Some(add) = producers[right.index()] else { return false };
                        let &[input, one] = add.inputs() else { return false };
                        let Some(extent) = inputs[input.index()] else { return false };
                        if !matches!(add.operation(), ArrayIrOperation::Dimension(DimensionOperation::Add(_)))
                            || constant(left) != Some(extent)
                            || constant(one) != Some(1)
                            || used[right.index()]
                        {
                            return false;
                        }

                        used[left.index()] = true;
                        used[right.index()] = true;
                        used[one.index()] = true;
                        stack.push((input, stride));
                    }
                    ArrayIrOperation::Dimension(DimensionOperation::Mul(_)) => {
                        let (factor, value, scale) = match (constant(left), constant(right)) {
                            (Some(scale), None) => (left, right, scale),
                            (None, Some(scale)) => (right, left, scale),
                            _ => return false,
                        };
                        let Some(stride) = stride.checked_mul(scale) else { return false };
                        used[factor.index()] = true;
                        stack.push((value, stride));
                    }
                    _ => return false,
                }
            }

            // Every digit appends adjacent copies of the rectangle already covered by the lower digits. Sort unit
            // extents first on a tie, since they leave the next stride unchanged.
            mixed |= digits.len() > 1;
            digits.sort_unstable();
            let mut span = block;
            for (stride, extent) in digits {
                if stride == 0 || stride != span {
                    return false;
                }

                let Some(limit) = span.checked_mul(extent) else { return false };
                if limit > MAX_DIMENSION_EXTENT {
                    return false;
                }

                span = limit;
            }

            // A non-constant output uses at least one digit. Its first stride proves a positive block size.
            visit(span / block);
        }

        mixed
            && (!disjoint
                || self
                    .program
                    .input_ids()
                    .iter()
                    .zip(extents)
                    .all(|(input, extent)| extent == 1 || used[input.index()]))
            && self.program.instructions().iter().all(|instruction| used[instruction.outputs()[0].index()])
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
    /// [`MAX_DIMENSION_EXTENT`], [`BlockMappingError::WindowLimitOverflow`] when a computed window limit exceeds that
    /// maximum, and [`BlockMappingError::OutOfBounds`] when a window extends beyond `array_shape` under
    /// [`BoundaryPolicy::InBounds`].
    pub fn evaluate(&self, inputs: &[DimensionValue], array_shape: &[usize]) -> Result<BlockWindow, BlockMappingError> {
        if array_shape.len() != self.rank() {
            return Err(BlockMappingError::RankMismatch { block_rank: self.rank(), array_rank: array_shape.len() });
        }

        let outputs = self.program.interpret(inputs.iter().cloned().map(ArrayIrValue::Dimension).collect())?;
        let starts = outputs
            .into_iter()
            .map(|output| {
                let ArrayIrValue::Dimension(start) = output else {
                    unreachable!("validated mapping outputs are dimensions");
                };
                start.extent()
            })
            .collect();
        self.window(starts, array_shape)
    }

    /// Applies the boundary policy to evaluated or proven element starts in block axis order.
    pub(crate) fn window(&self, starts: Vec<usize>, array_shape: &[usize]) -> Result<BlockWindow, BlockMappingError> {
        let mut axes = Vec::with_capacity(starts.len());
        let mut requires_mask = false;

        for (axis, ((&start, &block_extent), &extent)) in
            starts.iter().zip(&self.block_shape).zip(array_shape).enumerate()
        {
            let valid_axis = self.boundary_policy.window_axis(axis, start, block_extent, extent)?;
            requires_mask |= valid_axis.start() != start || valid_axis.size() != block_extent;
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
    /// work in partial evaluation. Every other instruction is reconstructed through
    /// [`DimensionOperation::with_input_types`] from the types of its actual inputs, folded when `ryft-core` proves an
    /// identity or singleton replacement, and elided when it is pure and its inferred output types are all static
    /// singletons, while constants are materialized lazily only when a remaining instruction or output uses them.
    /// Singleton static outputs, including those of instructions retained for runtime assertions, also propagate their
    /// exact values into subsequent instructions, and [`Program::into_simplified`] removes any upstream pure
    /// instructions whose consumers folded away, so refined bounds and constants propagate through chains of arithmetic
    /// and an operation requires a runtime assertion only when its actual inputs leave a failure possible. No reference
    /// or device effect can occur in a validated mapping.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMappingError::TooManySpecializationValues`] when `values` has more elements than the mapping has
    /// inputs, [`BlockMappingError::SharedSpecializationIdentity`] when a bound input shares a dimension identity with
    /// a remaining input, and [`BlockMappingError::Program`] when a value lies outside the bounds of its parameter,
    /// when bound values disagree on a shared identity, when checked arithmetic over constant inputs fails (e.g.,
    /// overflow, underflow of a plain subtraction, or division by zero), and when a rebuilt operation rejects the
    /// bounds of its actual inputs (e.g., a subtraction whose right-hand side input always exceeds its left-hand
    /// side input).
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

            let operation = ArrayIrOperation::<Array>::Dimension(operation.with_input_types(&input_types)?);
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

            if operation.effects().summary().is_pure()
                && let Some(extents) = output_types
                    .iter()
                    .map(|output_type| match output_type {
                        ArrayIrType::Dimension(dimension_type) => {
                            dimension_type.extent().map(|extent| (dimension_type, extent))
                        }
                        _ => unreachable!("validated mapping instruction outputs are dimensions"),
                    })
                    .collect::<Option<Vec<_>>>()
            {
                for (output, (dimension_type, extent)) in instruction.outputs().iter().zip(extents) {
                    constants[output.index()] = Some(ArrayIrValue::Dimension(
                        DimensionValue::new(dimension_type.clone(), extent)
                            .map_err(TypeError::from)
                            .map_err(ProgramError::from)?,
                    ));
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

        let program = builder
            .build(outputs, vec![Placeholder; remaining], vec![Placeholder; self.block_shape.len()])?
            .into_simplified()?;

        Self::new(program, self.block_shape.clone(), self.boundary_policy)
    }

    /// Returns whether the window checks of [`Self::evaluate`] pass for every coordinate admitted by both
    /// `grid_extents` and the leading mapping input types, every binding admitted by any remaining mapping input types,
    /// and every full array of shape `array_shape`.
    ///
    /// [`KernelCallOperation::specialize_grid`](crate::KernelCallOperation::specialize_grid) replaces dynamic grid
    /// extents with static ones without rewriting the mapping programs, so [`Self::has_total_windows`] alone still
    /// observes the wider unspecialized input bounds. When that check does not suffice, this function tightens the
    /// leading `grid_extents.len()` inputs with the coordinate bounds implied by `grid_extents` and propagates narrowed
    /// types forward through total dimension instructions (i.e., instructions whose operations have no runtime
    /// assertion effects), while every other atom keeps its declared type. A grid with a zero extent evaluates no
    /// windows and therefore passes whenever `grid_extents` does not exceed the mapping input count and `array_shape`
    /// has matching rank and finite extents within [`MAX_DIMENSION_EXTENT`].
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

        // A maximum of `None` leaves the narrowed type unbounded above, as does a maximum whose exclusive upper bound
        // `maximum + 1` overflows `usize`. Both remain sound because no extent exceeds `MAX_DIMENSION_EXTENT`. An empty
        // range returns `None`, because no admitted coordinate reaches that atom.
        let narrowed_type = |index: usize, lower: usize, maximum: Option<usize>| -> Option<DimensionType> {
            match maximum {
                Some(maximum) if lower > maximum => None,
                Some(maximum) if lower == maximum => Some(DimensionType::from(Dimension::Static(lower))),
                _ => {
                    let upper = maximum.and_then(|maximum| maximum.checked_add(1));
                    Some(DimensionType::new(format!("atom_{index}"), DimensionBounds::new(lower, upper).unwrap()))
                }
            }
        };

        // Every atom starts from its declared type, so that an instruction whose output cannot be narrowed (e.g.,
        // because it carries a runtime assertion) still provides sound bounds to the instructions that consume it.
        let mut narrowed_types = self
            .program
            .atoms()
            .iter()
            .map(|atom| match atom.r#type().into_owned() {
                ArrayIrType::Dimension(r#type) => Some(r#type),
                _ => unreachable!("validated mapping atoms are dimensions"),
            })
            .collect::<Vec<_>>();

        for (&input, grid_maximum) in self.program.input_ids().iter().zip(grid_maximums) {
            let Some(grid_maximum) = grid_maximum else { continue };
            let input_type = narrowed_types[input.index()].as_ref().unwrap();
            let lower = input_type.bounds().lower();
            let maximum =
                maximum_admitted_extent(input_type).map_or(grid_maximum, |declared| declared.min(grid_maximum));
            narrowed_types[input.index()] = narrowed_type(input.index(), lower, Some(maximum));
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
                    Some((extent, Some(extent)))
                }
                _ => {
                    let Some(input_types) = instruction
                        .inputs()
                        .iter()
                        .map(|input| narrowed_types[input.index()].clone())
                        .collect::<Option<Vec<_>>>()
                    else {
                        narrowed_types[output] = None;
                        continue;
                    };
                    operation
                        .with_input_types(&input_types)
                        .ok()
                        .and_then(|rebuilt| rebuilt.infer_output_types(&input_types, &[]).ok())
                        .and_then(|mut output_types| output_types.pop())
                        .map(|r#type| (r#type.bounds().lower(), maximum_admitted_extent(&r#type)))
                }
            };

            if let Some((lower, maximum)) = inferred {
                let output_type = narrowed_types[output].as_ref().unwrap();
                let lower = lower.max(output_type.bounds().lower());
                let maximum = match (maximum, maximum_admitted_extent(output_type)) {
                    (Some(inferred), Some(declared)) => Some(inferred.min(declared)),
                    (inferred, declared) => inferred.or(declared),
                };
                narrowed_types[output] = narrowed_type(output, lower, maximum);
            }
        }

        self.program.output_ids().iter().zip(&self.block_shape).zip(array_shape.dimensions()).all(
            |((&output, &size), extent)| {
                narrowed_types[output.index()]
                    .as_ref()
                    .is_some_and(|start_type| self.boundary_policy.has_total_axis_window(start_type, size, extent))
            },
        )
    }

    /// Checks that all intermediate dimensions and starts are nondecreasing in every coordinate. Dimension values
    /// are nonnegative, so checking the last grid point also detects overflow in any intermediate sum or product.
    /// A varying divisor could make an earlier quotient larger or undefined. Check every instruction, including
    /// unused results, because evaluating the mapping can fail before it returns a start.
    pub(crate) fn has_monotone_starts(&self) -> bool {
        self.program.instructions().iter().all(|instruction| match instruction.operation() {
            ArrayIrOperation::Dimension(
                DimensionOperation::Constant(_) | DimensionOperation::Add(_) | DimensionOperation::Mul(_),
            ) => true,
            ArrayIrOperation::Dimension(DimensionOperation::Div(_)) => {
                let [_, divisor] = instruction.inputs() else { return false };
                self.constant_extent(*divisor).is_some_and(|(extent, _)| extent > 0)
            }
            _ => false,
        })
    }

    /// Recognizes straight-line `Constant`, `Add`, and `Mul` mappings whose outputs each have the affine form
    /// `offset + stride * input` in at most one input, with no dead instructions. Repeated inputs across output axes,
    /// non-zero constant offsets, and strides differing from [`Self::block_shape`] are all admitted.
    pub(crate) fn affine_axes(&self) -> Option<Vec<AffineWindowAxis>> {
        let instruction_count = self.program.instructions().len();
        let mut expressions = vec![None; self.program.atoms().len()];
        let mut producer_instruction = vec![None; self.program.atoms().len()];

        for (index, atom) in self.program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                expressions[index] = Some(AffineWindowAxis::new(value.extent(), None));
            }
        }

        for (input_index, &atom) in self.program.input_ids().iter().enumerate() {
            expressions[atom.index()] = Some(AffineWindowAxis::new(0, Some((input_index, NonZeroUsize::MIN))));
        }

        for (instruction_index, instruction) in self.program.instructions().iter().enumerate() {
            if instruction.outputs().len() != 1 {
                return None;
            }

            let output = instruction.outputs()[0].index();
            let expression = match instruction.operation() {
                ArrayIrOperation::Dimension(DimensionOperation::Constant(constant)) => {
                    AffineWindowAxis::new(constant.value().extent(), None)
                }
                ArrayIrOperation::Dimension(DimensionOperation::Add(_)) => {
                    let [left, right] = instruction.inputs() else { return None };

                    let left = expressions[left.index()]?;
                    let right = expressions[right.index()]?;
                    let offset =
                        left.offset.checked_add(right.offset).filter(|&offset| offset <= MAX_DIMENSION_EXTENT)?;

                    let term = match (left.term, right.term) {
                        (None, None) => None,
                        (Some(term), None) | (None, Some(term)) => Some(term),
                        (Some((left_input, left_stride)), Some((right_input, right_stride)))
                            if left_input == right_input =>
                        {
                            let stride = left_stride
                                .get()
                                .checked_add(right_stride.get())
                                .filter(|&stride| stride <= MAX_DIMENSION_EXTENT)?;

                            Some((left_input, NonZeroUsize::new(stride).unwrap()))
                        }
                        (Some(_), Some(_)) => return None,
                    };
                    AffineWindowAxis::new(offset, term)
                }
                ArrayIrOperation::Dimension(DimensionOperation::Mul(_)) => {
                    let [left, right] = instruction.inputs() else { return None };
                    let left = expressions[left.index()]?;
                    let right = expressions[right.index()]?;
                    let scale = |factor: usize, axis: AffineWindowAxis| -> Option<AffineWindowAxis> {
                        if factor == 0 {
                            return Some(AffineWindowAxis::new(0, None));
                        }

                        let offset =
                            factor.checked_mul(axis.offset).filter(|&offset| offset <= MAX_DIMENSION_EXTENT)?;
                        let term = match axis.term {
                            None => None,
                            Some((input, stride)) => {
                                let stride = factor
                                    .checked_mul(stride.get())
                                    .filter(|&stride| stride <= MAX_DIMENSION_EXTENT)?;
                                Some((input, NonZeroUsize::new(stride).unwrap()))
                            }
                        };

                        Some(AffineWindowAxis::new(offset, term))
                    };

                    match (left.term, right.term) {
                        (None, _) => scale(left.offset, right)?,
                        (_, None) => scale(right.offset, left)?,
                        (Some(_), Some(_)) => return None,
                    }
                }
                _ => return None,
            };
            expressions[output] = Some(expression);
            producer_instruction[output] = Some(instruction_index);
        }

        let mut used_instructions = vec![false; instruction_count];
        let mut stack = self.program.output_ids().to_vec();

        while let Some(atom) = stack.pop() {
            if let Some(instruction_index) = producer_instruction[atom.index()]
                && !used_instructions[instruction_index]
            {
                used_instructions[instruction_index] = true;
                stack.extend_from_slice(self.program.instructions()[instruction_index].inputs());
            }
        }

        if !used_instructions.into_iter().all(|used| used) {
            return None;
        }

        self.program.output_ids().iter().map(|output| expressions[output.index()]).collect()
    }

    /// Returns the element start of this mapping along `axis`.
    pub(crate) fn start(&self, axis: usize) -> Result<BlockStart, ProgramError> {
        let program = self.program.clone().with_outputs(&[axis])?.into_simplified()?;
        let start = Self { program, block_shape: vec![1], boundary_policy: BoundaryPolicy::InBounds };
        if let Some([AffineWindowAxis { offset, term: None }]) = start.affine_axes().as_deref() {
            return Ok(BlockStart::Constant(*offset));
        }

        // Dimension arithmetic always has a key.
        Ok(BlockStart::Varying(start.program.encode_semantic_key(&mut SemanticKeyEncoder::new()).unwrap()))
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

/// Recognized affine start expression `offset + stride * input` in at most one input for one axis of a
/// [`BlockMapping`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AffineWindowAxis {
    /// Constant element offset added to the scaled input coordinate.
    offset: usize,

    /// Optional `(input_index, stride)` term scaling at most one mapping input by a positive stride.
    term: Option<(usize, NonZeroUsize)>,
}

impl AffineWindowAxis {
    /// Creates an affine start expression from `offset` and an optional `(input_index, stride)` term.
    #[inline]
    const fn new(offset: usize, term: Option<(usize, NonZeroUsize)>) -> Self {
        Self { offset, term }
    }

    /// Returns the mapping input index that varies this axis, if any.
    #[inline]
    pub(crate) const fn input(&self) -> Option<usize> {
        match self.term {
            Some((input, _)) => Some(input),
            None => None,
        }
    }

    /// Returns the positive element stride along [`Self::input`], or `0` when this axis is constant.
    #[inline]
    pub(crate) const fn stride(&self) -> usize {
        match self.term {
            Some((_, stride)) => stride.get(),
            None => 0,
        }
    }
}

/// Element start of a [`BlockMapping`] along one axis.
#[derive(PartialEq)]
pub(crate) enum BlockStart {
    /// The start is the same for all mapping inputs.
    Constant(usize),

    /// The start depends on the mapping inputs. Equal keys identify equal expressions.
    Varying(ProgramKey<ArrayIrValue<Array>, ArrayIrOperation<Array>>),
}

/// Returns the largest extent that `r#type` admits, or [`None`] when its bounds have no finite upper bound or its
/// static extent exceeds [`MAX_DIMENSION_EXTENT`]. [`DimensionType::maximum_extent`] alone is not enough, because
/// bounds have an exclusive upper bound and an extent of [`usize::MAX`] has none that is representable, so such bounds
/// report no upper bound at all. On targets whose [`usize`] is narrower than 64 bits, [`MAX_DIMENSION_EXTENT`] equals
/// [`usize::MAX`] and such an extent is valid. A static extent is therefore read directly, and bounds without an upper
/// bound admit at most [`usize::MAX`] on those targets, which keeps ranges that end there finite. A static extent
/// beyond [`MAX_DIMENSION_EXTENT`] is rejected rather than capped as [`DimensionType::maximum_extent`] would.
fn maximum_admitted_extent(r#type: &DimensionType) -> Option<usize> {
    match r#type.dimension() {
        Dimension::Static(extent) => (*extent <= MAX_DIMENSION_EXTENT).then_some(*extent),
        Dimension::Dynamic(_) => {
            r#type.maximum_extent().or((MAX_DIMENSION_EXTENT == usize::MAX).then_some(MAX_DIMENSION_EXTENT))
        }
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
        ArrayType, CONDITION_OPERATION_NAME, ConditionOperation, ConstantOperation, DIMENSION_DIV_OPERATION_NAME,
        DIMENSION_MUL_OPERATION_NAME, DataType, DimensionAddOperation, DimensionDivOperation, DimensionMaxOperation,
        DimensionMinOperation, DimensionMulOperation, DimensionPowOperation, DimensionRemOperation,
        DimensionSubOperation, DimensionVariable, EffectClass, EffectClasses, ParameterError, Provenance,
        ProvenanceScope, ReferenceType, RegionId, SaturatingSubOperation, SerializedDimensionVariable,
        ZERO_OPERATION_NAME, ZeroOperation,
    };

    use crate::authoring::MappingExpression::{Constant, GridCoordinate, Prefetch};
    use crate::authoring::{MappingExpression, ParameterWindow};
    use crate::calls::KernelCallOperation;
    use crate::grids::GridAxis;
    use crate::validation::KernelParameterAccess;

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

    /// Builds a mapping through the block index API used by generated kernel definitions.
    fn indexed_mapping(grid: &Grid, block_shape: Vec<usize>, indices: Vec<MappingExpression>) -> BlockMapping {
        let r#type = ArrayType::new_static(DataType::I32, vec![1; block_shape.len()]);
        let window = ParameterWindow::BlockIndices { block_shape, boundary: BoundaryPolicy::Masked, indices };
        let call = KernelCallOperation::from_windows(
            grid.clone(),
            vec![(r#type, KernelParameterAccess::WriteOnly, window)],
            vec![],
        )
        .unwrap();
        call.parameters()[0].mapping().clone()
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
                "block mapping instruction ^1[2] applies `{ZERO_OPERATION_NAME}`, which is not a supported \
                 straight-line dimension operation",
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
    fn test_boundary_policy_has_total_axis_window() {
        let bounded_start = DimensionType::new("start", DimensionBounds::non_negative(Some(3)).unwrap());
        assert!(BoundaryPolicy::InBounds.has_total_axis_window(&bounded_start, 2, &Dimension::Static(4)));
        assert!(!BoundaryPolicy::InBounds.has_total_axis_window(&bounded_start, 2, &Dimension::Static(3)));
        assert!(BoundaryPolicy::Masked.has_total_axis_window(&bounded_start, 2, &Dimension::Static(3)));

        let dynamic_extent =
            Dimension::Dynamic(DimensionVariable::new("extent", DimensionBounds::new(4, Some(9)).unwrap()));
        assert!(BoundaryPolicy::InBounds.has_total_axis_window(&bounded_start, 2, &dynamic_extent));

        let narrow_extent =
            Dimension::Dynamic(DimensionVariable::new("extent", DimensionBounds::new(3, Some(9)).unwrap()));
        assert!(!BoundaryPolicy::InBounds.has_total_axis_window(&bounded_start, 2, &narrow_extent));
        assert!(BoundaryPolicy::Masked.has_total_axis_window(&bounded_start, 2, &narrow_extent));

        let unbounded_extent = Dimension::Dynamic(DimensionVariable::new("extent", DimensionBounds::at_least(4)));
        assert!(!BoundaryPolicy::InBounds.has_total_axis_window(&bounded_start, 2, &unbounded_extent));
        assert!(!BoundaryPolicy::Masked.has_total_axis_window(&bounded_start, 2, &unbounded_extent));

        let unbounded_start = DimensionType::new("start", DimensionBounds::unbounded());
        assert!(!BoundaryPolicy::Masked.has_total_axis_window(&unbounded_start, 2, &Dimension::Static(4)));

        let max_start = DimensionType::from(Dimension::Static(MAX_DIMENSION_EXTENT));
        assert!(BoundaryPolicy::Masked.has_total_axis_window(&max_start, 0, &Dimension::Static(MAX_DIMENSION_EXTENT)));
        assert!(!BoundaryPolicy::Masked.has_total_axis_window(&max_start, 1, &Dimension::Static(MAX_DIMENSION_EXTENT)));
    }

    #[test]
    fn test_boundary_policy_has_total_windows() {
        let shape = Shape::new(vec![Dimension::Static(4), Dimension::Static(5)]);
        let block_shape = [2, 3];
        let starts = [
            ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2))),
            ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2))),
        ];

        assert!(BoundaryPolicy::InBounds.has_total_windows(&starts, &block_shape, &shape));
        assert!(BoundaryPolicy::InBounds.has_total_windows(&[], &[], &Shape::new(vec![])));

        assert!(!BoundaryPolicy::Masked.has_total_windows(&starts[..1], &block_shape, &shape));
        assert!(!BoundaryPolicy::Masked.has_total_windows(
            &starts,
            &block_shape,
            &Shape::new(vec![Dimension::Static(4)]),
        ));

        let non_dimension_start = [starts[0].clone(), ArrayIrType::Array(ArrayType::scalar(DataType::I32))];
        assert!(!BoundaryPolicy::Masked.has_total_windows(&non_dimension_start, &block_shape, &shape));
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
    fn test_block_mapping_new_rejects_invalid_instruction_signatures() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let zero = DimensionValue::constant(0).unwrap();
        let output = builder.add_instruction(ConstantOperation::new(zero.clone()), vec![], vec![], None).unwrap()[0];
        let program = builder.build(vec![output], vec![], vec![Placeholder]).unwrap();

        // Remapping preserves the empty input list of the constant.
        let multiply = DimensionMulOperation::new(&zero.r#type(), &zero.r#type()).unwrap();
        let missing_inputs = program.map_operations(|_| Ok(multiply.clone().into())).unwrap();
        assert_eq!(
            BlockMapping::new(missing_inputs, vec![1], BoundaryPolicy::InBounds),
            Err(BlockMappingError::Program(ProgramError::from(TypeError::invalid("expected 2 inputs but got 0")))),
        );

        // The new literal has the right arity, but its start no longer satisfies the stored bound.
        let one = ConstantOperation::new(DimensionValue::constant(1).unwrap());
        let stale_output = program.map_operations(|_| Ok(one.clone().into())).unwrap();
        assert_eq!(
            BlockMapping::new(stale_output, vec![1], BoundaryPolicy::InBounds),
            Err(BlockMappingError::Program(ProgramError::MalformedProgram(
                "block mapping instruction ^0[0] produces `dimension<1>` but its output atom has type `dimension<0>`"
                    .to_owned(),
            ))),
        );
    }

    #[test]
    fn test_block_mapping_whole_array() {
        let types = [DimensionType::new("i", DimensionBounds::non_negative(Some(8)).unwrap())];
        for (shape, program) in [
            (
                vec![4, 2],
                indoc! {"
                    lambda %0:dimension<i ∈ [0, 8)> .
                    let %1:dimension<0> = const 0
                    in (%1, %1)"},
            ),
            (vec![], "lambda %0:dimension<i ∈ [0, 8)> .\nin ()"),
        ] {
            let mapping = BlockMapping::whole_array(&types, shape.clone()).unwrap();
            assert_eq!(mapping.program().to_string(), program);
            assert_eq!(mapping.block_shape(), shape);
            assert_eq!(mapping.boundary_policy(), BoundaryPolicy::InBounds);
        }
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

        // Both multiplication input orders and constant zero starts are recognized.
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
    fn test_block_mapping_tiling_counts() {
        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(2)]).unwrap();
        let index = GridCoordinate(1) * Constant(3) + GridCoordinate(0);
        let mapping = indexed_mapping(&grid, vec![4, 128], vec![index, Constant(0)]);
        assert_eq!(mapping.tiling_counts(&grid), Some(vec![6, 1]));

        let diagonal = indexed_mapping(&grid, vec![1, 2], vec![GridCoordinate(0), GridCoordinate(0)]);
        assert_eq!(diagonal.tiling_counts(&grid), Some(vec![3, 3]));

        let empty = Grid::new(vec![GridAxis::parallel(0), GridAxis::sequential(2)]).unwrap();
        assert_eq!(diagonal.tiling_counts(&empty), Some(vec![0, 0]));
        assert_eq!(mapping.tiling_counts(&empty), None);
        assert_eq!(diagonal.tiling_counts(&Grid::new(vec![]).unwrap()), None);

        let gap = GridCoordinate(1) * Constant(4) + GridCoordinate(0);
        let mapping = indexed_mapping(&grid, vec![1, 4], vec![Constant(0), gap]);
        assert_eq!(mapping.tiling_counts(&grid), None);
    }

    #[test]
    fn test_block_mapping_has_complete_tiles() {
        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(2)]).unwrap();
        let index = GridCoordinate(1) * Constant(3) + GridCoordinate(0);
        let mapping = indexed_mapping(&grid, vec![4, 8], vec![index, Constant(0)]);
        assert!(mapping.has_complete_tiles(&grid, &[24, 8]));
        assert!(mapping.has_complete_tiles(&grid, &[25, 8]));
        assert!(!mapping.has_complete_tiles(&grid, &[23, 8]));
        assert!(!mapping.has_complete_tiles(&grid, &[24, 7]));
        assert!(!mapping.has_complete_tiles(&grid, &[24]));

        let repeated = indexed_mapping(&grid, vec![1, 2], vec![GridCoordinate(0), Constant(0)]);
        assert!(repeated.has_complete_tiles(&grid, &[3, 2]));
        let empty = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(0)]).unwrap();
        assert!(!repeated.has_complete_tiles(&empty, &[3, 2]));

        // Columns share a row window. Its last row is in bounds, but the windows are not disjoint.
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(5), GridAxis::parallel(3)]).unwrap();
        let row = GridCoordinate(0) * Constant(3) + GridCoordinate(2);
        let shared = indexed_mapping(&grid, vec![4, 8], vec![row, Constant(0)]);
        assert_eq!(shared.tiling_counts(&grid), Some(vec![6, 1]));
        assert!(shared.has_complete_tiles(&grid, &[24, 8]));
        assert!(!shared.has_complete_tiles(&grid, &[23, 8]));
        assert!(!shared.has_mixed_radix_tiling(&grid));

        // The rows of odd columns run backward. Their bounds prove that every block fits.
        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::parallel(2)]).unwrap();
        let backward = Constant(2).saturating_sub(GridCoordinate(0));
        let row = (GridCoordinate(0) * (Constant(1) - GridCoordinate(1))).max(backward * GridCoordinate(1));
        let snake = indexed_mapping(&grid, vec![4, 8], vec![row, GridCoordinate(1)]);
        assert_eq!(snake.tiling_counts(&grid), None);
        assert!(snake.has_complete_tiles(&grid, &[12, 16]));
        assert!(!snake.has_complete_tiles(&grid, &[11, 16]));
        assert!(!snake.has_complete_tiles(&grid, &[12, 15]));

        // Row four is not the start of a block with eight rows, even though the block fits.
        assert!(!snake.with_block_shape(vec![8, 8]).unwrap().has_complete_tiles(&grid, &[16, 16]));
    }

    #[test]
    fn test_block_mapping_has_mixed_radix_tiling() {
        // The three digits have extents 3, 4 and 2. Their strides in elements are 4, 12 and 48.
        let grid = Grid::new(vec![
            GridAxis::parallel(3),
            GridAxis::sequential(4),
            GridAxis::parallel(2),
            GridAxis::sequential(2),
        ])
        .unwrap();

        let worker = Constant(3) - (GridCoordinate(0) + Constant(1));
        let index = GridCoordinate(3) * Constant(12) + worker + Constant(3) * GridCoordinate(1);
        let mapping = indexed_mapping(&grid, vec![4, 1, 1], vec![index, GridCoordinate(2), Constant(0)]);
        assert!(mapping.has_mixed_radix_tiling(&grid));
        assert_eq!(mapping.tiling_axes(), None);

        let mut starts = Vec::new();
        for point in grid.points(&[3, 4, 2, 2]).unwrap() {
            let window = mapping.evaluate(&inputs(&mapping, &point), &[96, 2, 1]).unwrap();
            starts.push(window.starts().to_vec());
        }
        starts.sort_unstable();
        let expected = (0..24).flat_map(|i| [vec![4 * i, 0, 0], vec![4 * i, 1, 0]]).collect::<Vec<_>>();
        assert_eq!(starts, expected);

        let grid = Grid::new(vec![GridAxis::parallel(1), GridAxis::sequential(3)]).unwrap();
        let mapping = indexed_mapping(&grid, vec![1], vec![GridCoordinate(1) + GridCoordinate(0)]);
        assert!(mapping.has_mixed_radix_tiling(&grid));

        let empty = Grid::new(vec![GridAxis::parallel(1), GridAxis::sequential(0)]).unwrap();
        assert!(!mapping.has_mixed_radix_tiling(&empty));
    }

    #[test]
    fn test_block_mapping_has_mixed_radix_tiling_invalid_digits() {
        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(4)]).unwrap();
        let index = GridCoordinate(0) + GridCoordinate(1) * Constant(3);
        for invalid in [
            GridCoordinate(0) + Constant(2) * GridCoordinate(1),
            GridCoordinate(0) + Constant(4) * GridCoordinate(1),
            GridCoordinate(0) * GridCoordinate(1),
            GridCoordinate(0) + Constant(3) * GridCoordinate(0),
            index.clone() + Constant(1),
            index.clone() * Constant(2),
            Constant(4) - (GridCoordinate(0) + Constant(1)) + GridCoordinate(1) * Constant(3),
            Constant(2) - (GridCoordinate(0) + Constant(1)) + GridCoordinate(1) * Constant(3),
            Constant(3) - (GridCoordinate(0) + Constant(2)) + GridCoordinate(1) * Constant(3),
        ] {
            let mapping = indexed_mapping(&grid, vec![2], vec![invalid]);
            assert!(!mapping.has_mixed_radix_tiling(&grid));
        }

        // Using a digit twice in different outputs leaves holes. Omitting a varying digit repeats windows.
        let repeated = indexed_mapping(&grid, vec![1, 2], vec![index.clone(), GridCoordinate(0)]);
        assert!(!repeated.has_mixed_radix_tiling(&grid));

        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(4), GridAxis::sequential(2)]).unwrap();
        let missing = indexed_mapping(&grid, vec![2], vec![index]);
        assert!(!missing.has_mixed_radix_tiling(&grid));
    }

    #[test]
    fn test_block_mapping_has_mixed_radix_tiling_dead_arithmetic() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let worker_type = DimensionType::new("worker", DimensionBounds::non_negative(Some(1)).unwrap());
        let step_type = DimensionType::new("step", DimensionBounds::unbounded());
        let worker = builder.add_input(worker_type.clone().into());
        let step = builder.add_input(step_type.clone().into());
        let start = builder
            .add_instruction(
                DimensionAddOperation::new(&worker_type, &step_type).unwrap(),
                vec![],
                vec![worker, step],
                None,
            )
            .unwrap()[0];

        // The start alone tiles correctly. An unrelated checked instruction could still fail during evaluation.
        builder
            .add_instruction(
                DimensionMulOperation::new(&step_type, &step_type).unwrap(),
                vec![],
                vec![step, step],
                None,
            )
            .unwrap();
        let program = builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let mapping = BlockMapping::new(program, vec![1], BoundaryPolicy::Masked).unwrap();
        let grid = Grid::new(vec![GridAxis::parallel(1), GridAxis::sequential(MAX_DIMENSION_EXTENT)]).unwrap();
        assert!(!mapping.has_mixed_radix_tiling(&grid));
    }

    #[test]
    fn test_block_mapping_has_mixed_radix_tiling_specialization() {
        let steps = DimensionVariable::new("steps", DimensionBounds::non_negative(Some(6)).unwrap());
        let grid = Grid::new(vec![GridAxis::parallel(3), GridAxis::sequential(Dimension::Dynamic(steps))]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::new_static(DataType::I32, [30]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![GridCoordinate(0) + Prefetch(0) * GridCoordinate(1)],
                },
            )],
            vec![ArrayType::scalar(DataType::U32)],
        )
        .unwrap();

        let fixed = call.specialize_grid(&[3, 5]).unwrap();
        assert!(!fixed.parameters()[0].mapping().has_mixed_radix_tiling(fixed.grid()));

        let exact = fixed.specialize_prefetch(&[Array::scalar(3u32).unwrap()]).unwrap();
        assert!(!exact.parameters()[0].mapping().has_mixed_radix_tiling(call.grid()));
        assert!(exact.parameters()[0].mapping().has_mixed_radix_tiling(exact.grid()));

        let gap = fixed.specialize_prefetch(&[Array::scalar(4u32).unwrap()]).unwrap();
        assert!(!gap.parameters()[0].mapping().has_mixed_radix_tiling(gap.grid()));
    }

    #[test]
    fn test_block_mapping_has_mixed_radix_tiling_window_limit_overflow() {
        // The final start fits, but the end of the final block would exceed the dimension limit by one.
        let steps = MAX_DIMENSION_EXTENT / 4 + 1;
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(steps)]).unwrap();
        let index = GridCoordinate(0) + Constant(2) * GridCoordinate(1);
        let mapping = indexed_mapping(&grid, vec![2], vec![index]);

        assert!(!mapping.has_mixed_radix_tiling(&grid));
        assert_eq!(
            mapping.evaluate(&inputs(&mapping, &[1, steps - 1]), &[1]),
            Err(BlockMappingError::WindowLimitOverflow { axis: 0, start: MAX_DIMENSION_EXTENT - 1, block_extent: 2 }),
        );
    }

    #[test]
    fn test_block_mapping_start() {
        let grid = Grid::new(vec![GridAxis::parallel(4), GridAxis::parallel(4)]).unwrap();
        let indices = vec![GridCoordinate(0), Constant(2), GridCoordinate(0), GridCoordinate(1), GridCoordinate(0)];
        let mapping = indexed_mapping(&grid, vec![2, 3, 2, 2, 1], indices);
        let starts = (0..mapping.rank()).map(|axis| mapping.start(axis).unwrap()).collect::<Vec<_>>();
        assert!(starts[1] == BlockStart::Constant(6));
        assert!(starts[0] == starts[2]);

        // The coordinate or its factor differs.
        assert!(starts[0] != starts[3]);
        assert!(starts[0] != starts[4]);
        assert!(matches!(starts[0], BlockStart::Varying(_)));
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
                    "dimension arithmetic overflow in `{DIMENSION_MUL_OPERATION_NAME}`; got \
                     left={MAX_DIMENSION_EXTENT}, right={MAX_DIMENSION_EXTENT}",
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

        // An unfolded pure instruction whose rebuilt output type is a static singleton is elided and feeds later
        // constant folding without leaving dead constant atoms or instructions behind.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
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
                let %1:dimension<0> = const 0
                in (%1)"
            },
        );
        assert_eq!(specialized.program().atoms().len(), 2);
        assert_eq!(specialized.tiling_axes(), Some(vec![None]));
        assert_eq!(specialized.evaluate(&inputs(&specialized, &[3]), &[4]).unwrap().starts(), &[0]);

        // Upstream pure instructions whose consumers fold to a singleton are pruned by simplification.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let two = DimensionValue::constant(2).unwrap();
        let double_operation = DimensionMulOperation::new(two.r#type().as_ref(), &coordinate_type).unwrap();
        let two = builder.add_constant(ArrayIrValue::Dimension(two));
        let doubled = builder.add_instruction(double_operation, vec![], vec![two, coordinate], None).unwrap()[0];
        let start = builder
            .add_instruction(SaturatingSubOperation::<DimensionType>::new(), vec![], vec![doubled, prefetch], None)
            .unwrap()[0];
        let upstream = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let specialized = upstream.specialize(&[DimensionValue::constant(8).unwrap()]).unwrap();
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
        assert_eq!(specialized.evaluate(&inputs(&specialized, &[3]), &[4]).unwrap().starts(), &[0]);

        // Singleton outputs of asserting instructions still fold downstream pure consumers while keeping the assertion.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let quotient = builder
            .add_instruction(
                DimensionDivOperation::new(&prefetch_type, &coordinate_type).unwrap(),
                vec![],
                vec![prefetch, coordinate],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(quotient_type) = builder.atoms()[quotient.index()].r#type().into_owned() else {
            unreachable!()
        };
        let block = DimensionValue::constant(4).unwrap();
        let scale_operation = DimensionMulOperation::new(&quotient_type, block.r#type().as_ref()).unwrap();
        let block = builder.add_constant(ArrayIrValue::Dimension(block));
        let start = builder.add_instruction(scale_operation, vec![], vec![quotient, block], None).unwrap()[0];
        let asserting = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let specialized = asserting.specialize(&[DimensionValue::constant(0).unwrap()]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<0> = const 0
                    %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                    %3:dimension<0> = const 0
                in (%3)"
            },
        );
        assert_eq!(specialized.program().effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(specialized.tiling_axes(), None);
        assert_eq!(specialized.evaluate(&inputs(&specialized, &[2]), &[4]).unwrap().starts(), &[0]);
        assert_eq!(
            specialized.evaluate(&inputs(&specialized, &[0]), &[4]),
            Err(BlockMappingError::Program(ProgramError::from(DimensionError::RequirementViolation {
                message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
            }))),
        );
    }

    #[test]
    fn test_block_mapping_specialize_preserves_tiling_and_window_totality() {
        // Specializing a tiling mapping without values rebuilds it unchanged, so its separable tiling is still
        // recognized.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(4)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::non_negative(None).unwrap());
        let factor = DimensionValue::constant(32).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());

        let operation = DimensionMulOperation::new(&coordinate_type, factor.r#type().as_ref()).unwrap();
        let factor_atom = builder.add_constant(ArrayIrValue::Dimension(factor.clone()));
        let product = builder.add_instruction(operation, vec![], vec![coordinate, factor_atom], None).unwrap()[0];
        let tiling = BlockMapping::new(
            builder.build(vec![product], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![32],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let specialized = tiling.specialize(&[]).unwrap();
        assert_eq!(
            specialized.program().to_string(),
            indoc! {"
                lambda %0:dimension<coordinate ∈ [0, 4)> .
                let %1:dimension<32> = const 32
                    %2:dimension<coordinate * 32 ∈ [0, 97)> = dimension_mul %0 %1
                in (%2)"
            },
        );
        assert_eq!(specialized.program().effects().classes(), EffectClasses::NONE);
        assert_eq!(specialized.tiling_axes(), Some(vec![Some(0)]));
        assert!(
            specialized.has_total_windows_for_grid(&[Dimension::Static(4)], &Shape::new(vec![Dimension::Static(128)])),
        );
        assert!(
            !specialized.has_total_windows_for_grid(&[Dimension::Static(4)], &Shape::new(vec![Dimension::Static(127)])),
        );

        // An affine mapping offset by a prefetched value has partial windows for every array until the offset is known.
        // Its specialized windows are total for an array that holds the last window, and a smaller grid narrows the
        // coordinate bounds so that a smaller array suffices.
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

        let affine = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![32],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let shape = |extent: usize| Shape::new(vec![Dimension::Static(extent)]);
        assert!(!affine.has_total_windows_for_grid(&[Dimension::Static(4)], &shape(MAX_DIMENSION_EXTENT)));

        let specialized = affine.specialize(&[DimensionValue::constant(5).unwrap()]).unwrap();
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
        assert_eq!(specialized.tiling_axes(), None);
        assert_eq!(
            specialized.affine_axes(),
            Some(vec![AffineWindowAxis::new(5, Some((0, NonZeroUsize::new(32).unwrap())))]),
        );
        assert!(specialized.has_total_windows_for_grid(&[Dimension::Static(4)], &shape(133)));
        assert!(!specialized.has_total_windows_for_grid(&[Dimension::Static(4)], &shape(132)));
        assert!(specialized.has_total_windows_for_grid(&[Dimension::Static(3)], &shape(101)));
        assert!(!specialized.has_total_windows_for_grid(&[Dimension::Static(3)], &shape(100)));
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
                    "dimension arithmetic overflow in `{DIMENSION_MUL_OPERATION_NAME}`; got \
                     left={MAX_DIMENSION_EXTENT}, right=4",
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
                    .has_total_windows_for_grid(&[Dimension::Static(0)], &Shape::new(vec![Dimension::Static(extent)])),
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
        // limit `4`), so an array of extent `2` is unproven until the grid is narrowed to extent `2` (i.e., coordinates
        // `0` and `1`, where `quotient`, `remainder`, `reduced`, and `start` are all `0`, or extent `1` where singleton
        // remainder propagation applies).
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
    fn test_block_mapping_has_total_windows_for_grid_identities_and_narrowed_bounds() {
        let one_element = Shape::new(vec![Dimension::Static(1)]);
        let four_elements = Shape::new(vec![Dimension::Static(4)]);

        // The builder already declares the same atom remainder `k % k` as zero, so the start `k + (k % k)` fits
        // `four_elements` exactly when narrowing `k` to the grid leaves it at most 3. Without narrowing, it reaches 7.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let positive = DimensionType::new("k", DimensionBounds::new(1, Some(8)).unwrap());
        let k = builder.add_input(positive.clone().into());
        let zero_remainder = builder
            .add_instruction(DimensionRemOperation::new(&positive, &positive).unwrap(), vec![], vec![k, k], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(zero_remainder_type) = builder.atoms()[zero_remainder.index()].r#type().into_owned()
        else {
            unreachable!()
        };
        let start = builder
            .add_instruction(
                DimensionAddOperation::new(&positive, &zero_remainder_type).unwrap(),
                vec![],
                vec![k, zero_remainder],
                None,
            )
            .unwrap()[0];

        let same_atom = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert!(!same_atom.has_total_windows(&four_elements));
        assert!(same_atom.has_total_windows_for_grid(&[Dimension::Static(4)], &four_elements));
        assert!(!same_atom.has_total_windows_for_grid(&[Dimension::Static(5)], &four_elements));

        // Distinct atoms sharing one declared `DimensionVariable` retain `a % b == 0` via declared output bounds.
        let shared_variable = DimensionVariable::new("shared", DimensionBounds::new(1, Some(8)).unwrap());
        let shared_type = DimensionType::from(shared_variable);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(shared_type.clone().into());
        let second = builder.add_input(shared_type.clone().into());
        let shared_remainder = builder
            .add_instruction(
                DimensionRemOperation::new(&shared_type, &shared_type).unwrap(),
                vec![],
                vec![first, second],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(shared_remainder_type) =
            builder.atoms()[shared_remainder.index()].r#type().into_owned()
        else {
            unreachable!()
        };
        let start = builder
            .add_instruction(
                DimensionAddOperation::new(&shared_type, &shared_remainder_type).unwrap(),
                vec![],
                vec![first, shared_remainder],
                None,
            )
            .unwrap()[0];

        let shared_inputs = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![2],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert!(!shared_inputs.has_total_windows(&four_elements));
        assert!(
            shared_inputs.has_total_windows_for_grid(&[Dimension::Static(3), Dimension::Static(3)], &four_elements),
        );

        // Distinct atoms with independent equal bounds stay distinct, so `a % b` can reach `1` on `[1, 3)` inputs.
        let left_type = DimensionType::new("a", DimensionBounds::new(1, Some(8)).unwrap());
        let right_type = DimensionType::new("b", DimensionBounds::new(1, Some(8)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let left = builder.add_input(left_type.clone().into());
        let right = builder.add_input(right_type.clone().into());
        let independent_remainder = builder
            .add_instruction(
                DimensionRemOperation::new(&left_type, &right_type).unwrap(),
                vec![],
                vec![left, right],
                None,
            )
            .unwrap()[0];
        let independent_inputs = BlockMapping::new(
            builder.build(vec![independent_remainder], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert!(
            !independent_inputs.has_total_windows_for_grid(&[Dimension::Static(3), Dimension::Static(3)], &one_element),
        );

        // Narrowing below an input's declared lower bound leaves no valid range and returns `false`.
        let shifted_type = DimensionType::new("shifted", DimensionBounds::new(2, Some(8)).unwrap());
        let two_value = DimensionValue::constant(2).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let shifted = builder.add_input(shifted_type.clone().into());
        let sub_operation = DimensionSubOperation::new(&shifted_type, two_value.r#type().as_ref()).unwrap();
        let two = builder.add_constant(ArrayIrValue::Dimension(two_value));
        let shifted_start = builder.add_instruction(sub_operation, vec![], vec![shifted, two], None).unwrap()[0];
        let narrowed_impossible = BlockMapping::new(
            builder.build(vec![shifted_start], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert!(!narrowed_impossible.has_total_windows(&four_elements));
        assert!(!narrowed_impossible.has_total_windows_for_grid(&[Dimension::Static(2)], &four_elements));
        assert!(narrowed_impossible.has_total_windows_for_grid(&[Dimension::Static(4)], &four_elements));

        // Wide mapping bounds on a small static grid and `i * 4` on a unit grid pass `InBounds`.
        let wide_type =
            DimensionType::new("wide", DimensionBounds::non_negative(Some(MAX_DIMENSION_EXTENT / 4)).unwrap());
        let four_value = DimensionValue::constant(4).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let wide = builder.add_input(wide_type.clone().into());
        let mul_operation = DimensionMulOperation::new(&wide_type, four_value.r#type().as_ref()).unwrap();
        let four = builder.add_constant(ArrayIrValue::Dimension(four_value));
        let scaled = builder.add_instruction(mul_operation, vec![], vec![wide, four], None).unwrap()[0];
        let unit_grid_tiled = BlockMapping::new(
            builder.build(vec![scaled], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![4],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        assert!(!unit_grid_tiled.has_total_windows(&four_elements));
        assert!(unit_grid_tiled.has_total_windows_for_grid(&[Dimension::Static(1)], &four_elements));
        assert!(!unit_grid_tiled.has_total_windows_for_grid(&[Dimension::Static(2)], &four_elements));

        // A static empty window at `MAX_DIMENSION_EXTENT` retains its totality proof, including on 32-bit targets,
        // where `MAX_DIMENSION_EXTENT` equals `usize::MAX` and its exclusive upper bound is not representable.
        assert!(BoundaryPolicy::InBounds.has_total_axis_window(
            &DimensionType::from(Dimension::Static(MAX_DIMENSION_EXTENT)),
            0,
            &Dimension::Static(MAX_DIMENSION_EXTENT),
        ));
    }

    #[test]
    fn test_block_mapping_has_total_windows_for_grid_small_range_soundness() {
        /// Reference interval arithmetic oracle matching the legacy manual switch in `has_total_windows_for_grid`, used
        /// to verify that every window proved total by the legacy rules is still proved total by the narrowed
        /// `DimensionOperation` inference pass.
        fn legacy_has_total_windows_for_grid(
            mapping: &BlockMapping,
            grid_extents: &[Dimension],
            array_shape: &Shape,
        ) -> bool {
            if grid_extents.len() != mapping.program.input_ids().len()
                || array_shape.rank() != mapping.block_shape.len()
            {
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

            let mut ranges = vec![None; mapping.program.atoms().len()];
            for (index, atom) in mapping.program.atoms().iter().enumerate() {
                if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                    let extent = value.extent();
                    if extent <= MAX_DIMENSION_EXTENT {
                        ranges[index] = Some((extent, extent));
                    }
                }
            }

            for (axis, &input) in mapping.program.input_ids().iter().enumerate() {
                let ArrayIrType::Dimension(input_type) = mapping.program.atoms()[input.index()].r#type().into_owned()
                else {
                    unreachable!()
                };
                let lower = input_type.bounds().lower();
                let declared = match input_type.dimension() {
                    Dimension::Static(extent) => (*extent <= MAX_DIMENSION_EXTENT).then_some(*extent),
                    Dimension::Dynamic(_) => input_type.maximum_extent(),
                };
                let maximum = match (declared, grid_maximums.get(axis).copied().flatten()) {
                    (Some(declared), Some(grid)) => Some(declared.min(grid)),
                    (Some(declared), None) => Some(declared),
                    (None, Some(grid)) => Some(grid),
                    (None, None) => None,
                };

                if let Some(maximum) = maximum
                    && lower <= maximum
                    && maximum <= MAX_DIMENSION_EXTENT
                {
                    ranges[input.index()] = Some((lower, maximum));
                }
            }

            for instruction in mapping.program.instructions() {
                let effects = instruction.operation().effects();
                if !effects.classes().is_empty() || effects.has_reference_effects() || instruction.outputs().len() != 1
                {
                    continue;
                }

                let output = instruction.outputs()[0].index();
                let ArrayIrOperation::Dimension(operation) = instruction.operation() else { unreachable!() };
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
                                    } else if right_lower > 0
                                        && (left == right || left_maximum == 0 || right_maximum == 1)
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
                    let ArrayIrType::Dimension(output_type) = mapping.program.atoms()[output].r#type().into_owned()
                    else {
                        unreachable!()
                    };
                    let lower = lower.max(output_type.bounds().lower());
                    let declared = match output_type.dimension() {
                        Dimension::Static(extent) => (*extent <= MAX_DIMENSION_EXTENT).then_some(*extent),
                        Dimension::Dynamic(_) => output_type.maximum_extent(),
                    };
                    let maximum = match declared {
                        Some(declared) => maximum.min(declared),
                        None => maximum,
                    };
                    if lower <= maximum {
                        ranges[output] = Some((lower, maximum));
                    }
                }
            }

            mapping.program.output_ids().iter().zip(&mapping.block_shape).zip(array_shape.dimensions()).all(
                |((&output, &size), extent)| {
                    let (minimum, maximum) = match extent {
                        Dimension::Static(extent) => (*extent, Some(*extent)),
                        Dimension::Dynamic(variable) => (
                            variable.bounds().lower(),
                            variable.bounds().upper().and_then(|upper| upper.checked_sub(1)),
                        ),
                    };
                    ranges[output.index()].and_then(|(_, start_maximum)| start_maximum.checked_add(size)).is_some_and(
                        |limit| {
                            limit <= MAX_DIMENSION_EXTENT
                                && maximum.is_some_and(|maximum| maximum <= MAX_DIMENSION_EXTENT)
                                && (mapping.boundary_policy == BoundaryPolicy::Masked || limit <= minimum)
                        },
                    )
                },
            )
        }
        let sample_operations = [
            DimensionOperation::<DimensionValue>::Max(
                DimensionMaxOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
            DimensionOperation::Min(
                DimensionMinOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
            DimensionOperation::Add(
                DimensionAddOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
            DimensionOperation::Sub(
                DimensionSubOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
            DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
            DimensionOperation::Mul(
                DimensionMulOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
            DimensionOperation::Div(
                DimensionDivOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(1)),
                )
                .unwrap(),
            ),
            DimensionOperation::Rem(
                DimensionRemOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(1)),
                )
                .unwrap(),
            ),
            DimensionOperation::Pow(
                DimensionPowOperation::new(
                    &DimensionType::from(Dimension::Static(0)),
                    &DimensionType::from(Dimension::Static(0)),
                )
                .unwrap(),
            ),
        ];

        // Exhaustively check every binary operation over bounds within `0..=6`, both on distinct atoms `(left, right)`
        // and on the same atom `(x, x)`. Every window that `legacy_has_total_windows_for_grid` proves total must still
        // be proved total by `has_total_windows_for_grid`, and every proved window must evaluate within bounds at every
        // concrete grid coordinate.
        for left_lower in 0..=5 {
            for left_upper in (left_lower + 1)..=6 {
                let left_type = DimensionType::new("left", DimensionBounds::new(left_lower, Some(left_upper)).unwrap());

                // Same atom `(x, x)` cases across `0..=6`.
                for template in &sample_operations {
                    if let Ok(operation) = template.with_input_types(&[left_type.clone(), left_type.clone()])
                        && operation.effects().classes().is_empty()
                    {
                        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                        let x = builder.add_input(left_type.clone().into());
                        let output = builder.add_instruction(operation, vec![], vec![x, x], None).unwrap()[0];
                        let mapping = BlockMapping::new(
                            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap(),
                            vec![1],
                            BoundaryPolicy::InBounds,
                        )
                        .unwrap();

                        for grid_x in (left_lower + 1)..=left_upper {
                            for array_extent in 0..=6 {
                                let shape = Shape::new(vec![Dimension::Static(array_extent)]);
                                let grid = [Dimension::Static(grid_x)];
                                let legacy = legacy_has_total_windows_for_grid(&mapping, &grid, &shape);
                                let actual = mapping.has_total_windows_for_grid(&grid, &shape);

                                assert!(!legacy || actual);
                                if actual {
                                    for value in left_lower..grid_x {
                                        assert!(mapping.evaluate(&inputs(&mapping, &[value]), &[array_extent]).is_ok());
                                    }
                                }
                            }
                        }
                    }
                }

                // Distinct atom `(left, right)` cases across `0..=6`.
                for right_lower in 0..=5 {
                    for right_upper in (right_lower + 1)..=6 {
                        let right_type =
                            DimensionType::new("right", DimensionBounds::new(right_lower, Some(right_upper)).unwrap());
                        for template in &sample_operations {
                            let Ok(operation) = template.with_input_types(&[left_type.clone(), right_type.clone()])
                            else {
                                continue;
                            };
                            if !operation.effects().classes().is_empty() {
                                continue;
                            }

                            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                            let left = builder.add_input(left_type.clone().into());
                            let right = builder.add_input(right_type.clone().into());
                            let output =
                                builder.add_instruction(operation, vec![], vec![left, right], None).unwrap()[0];
                            let mapping = BlockMapping::new(
                                builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
                                vec![1],
                                BoundaryPolicy::InBounds,
                            )
                            .unwrap();

                            for grid_left in (left_lower + 1)..=left_upper {
                                for grid_right in (right_lower + 1)..=right_upper {
                                    for array_extent in [0usize, 1, 3, 6] {
                                        let shape = Shape::new(vec![Dimension::Static(array_extent)]);
                                        let grid = [Dimension::Static(grid_left), Dimension::Static(grid_right)];
                                        let legacy = legacy_has_total_windows_for_grid(&mapping, &grid, &shape);
                                        let actual = mapping.has_total_windows_for_grid(&grid, &shape);
                                        assert!(!legacy || actual);

                                        if actual {
                                            for left_extent in left_lower..grid_left {
                                                for right_extent in right_lower..grid_right {
                                                    assert!(
                                                        mapping
                                                            .evaluate(
                                                                &inputs(&mapping, &[left_extent, right_extent]),
                                                                &[array_extent],
                                                            )
                                                            .is_ok(),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // The multistep non-monotone start `2 - ((i + 1) % 3)` is proved exactly when the array fits its largest start,
        // which is `1` for grids of at most two programs and `2` otherwise, and every proof is sound for each
        // concrete coordinate.
        for upper in 1..=7 {
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(upper)).unwrap());
            let one_value = DimensionValue::constant(1).unwrap();
            let two_value = DimensionValue::constant(2).unwrap();
            let three_value = DimensionValue::constant(3).unwrap();

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate = builder.add_input(coordinate_type.clone().into());
            let add_operation = DimensionAddOperation::new(&coordinate_type, one_value.r#type().as_ref()).unwrap();
            let one = builder.add_constant(ArrayIrValue::Dimension(one_value));
            let shifted = builder.add_instruction(add_operation, vec![], vec![coordinate, one], None).unwrap()[0];
            let ArrayIrType::Dimension(shifted_type) = builder.atoms()[shifted.index()].r#type().into_owned() else {
                unreachable!()
            };

            let rem_operation = DimensionRemOperation::new(&shifted_type, three_value.r#type().as_ref()).unwrap();
            let three = builder.add_constant(ArrayIrValue::Dimension(three_value));
            let wrapped = builder.add_instruction(rem_operation, vec![], vec![shifted, three], None).unwrap()[0];
            let ArrayIrType::Dimension(wrapped_type) = builder.atoms()[wrapped.index()].r#type().into_owned() else {
                unreachable!()
            };

            let sub_operation = DimensionSubOperation::new(two_value.r#type().as_ref(), &wrapped_type).unwrap();
            let two = builder.add_constant(ArrayIrValue::Dimension(two_value));
            let start = builder.add_instruction(sub_operation, vec![], vec![two, wrapped], None).unwrap()[0];
            let mapping = BlockMapping::new(
                builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                vec![1],
                BoundaryPolicy::InBounds,
            )
            .unwrap();

            for grid_extent in 1..=upper {
                let required_extent = if grid_extent <= 2 { 2 } else { 3 };
                for array_extent in 1..=4 {
                    let shape = Shape::new(vec![Dimension::Static(array_extent)]);
                    let proved = mapping.has_total_windows_for_grid(&[Dimension::Static(grid_extent)], &shape);
                    assert_eq!(proved, array_extent >= required_extent);

                    if proved {
                        for coordinate in 0..grid_extent {
                            assert!(mapping.evaluate(&inputs(&mapping, &[coordinate]), &[array_extent]).is_ok());
                        }
                    }
                }
            }
        }

        // The start `((i + (MAX_DIMENSION_EXTENT - 1)) % 2) + j` passes through the range
        // `[MAX_DIMENSION_EXTENT - 1, MAX_DIMENSION_EXTENT]`, whose exclusive upper bound does not fit `usize` on
        // targets narrower than 64 bits. The proof must keep that finite range so that the remainder bounds the start.
        let first_type = DimensionType::new("first", DimensionBounds::non_negative(Some(2)).unwrap());
        let second_type = DimensionType::new("second", DimensionBounds::non_negative(Some(3)).unwrap());
        let offset_value = DimensionValue::constant(MAX_DIMENSION_EXTENT - 1).unwrap();
        let two_value = DimensionValue::constant(2).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(first_type.clone().into());
        let second = builder.add_input(second_type.clone().into());
        let offset_operation = DimensionAddOperation::new(&first_type, offset_value.r#type().as_ref()).unwrap();
        let offset = builder.add_constant(ArrayIrValue::Dimension(offset_value));
        let shifted = builder.add_instruction(offset_operation, vec![], vec![first, offset], None).unwrap()[0];
        let ArrayIrType::Dimension(shifted_type) = builder.atoms()[shifted.index()].r#type().into_owned() else {
            unreachable!()
        };
        let parity_operation = DimensionRemOperation::new(&shifted_type, two_value.r#type().as_ref()).unwrap();
        let two = builder.add_constant(ArrayIrValue::Dimension(two_value));
        let parity = builder.add_instruction(parity_operation, vec![], vec![shifted, two], None).unwrap()[0];
        let ArrayIrType::Dimension(parity_type) = builder.atoms()[parity.index()].r#type().into_owned() else {
            unreachable!()
        };
        let start_operation = DimensionAddOperation::new(&parity_type, &second_type).unwrap();
        let start = builder.add_instruction(start_operation, vec![], vec![parity, second], None).unwrap()[0];
        let wrapped_offset = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let two_elements = Shape::new(vec![Dimension::Static(2)]);
        assert!(!wrapped_offset.has_total_windows(&two_elements));
        assert!(
            wrapped_offset.has_total_windows_for_grid(&[Dimension::Static(2), Dimension::Static(1)], &two_elements),
        );
        assert!(
            !wrapped_offset.has_total_windows_for_grid(&[Dimension::Static(2), Dimension::Static(2)], &two_elements),
        );
        assert_eq!(wrapped_offset.evaluate(&inputs(&wrapped_offset, &[0, 0]), &[2]).unwrap().starts(), &[0]);
        assert_eq!(wrapped_offset.evaluate(&inputs(&wrapped_offset, &[1, 0]), &[2]).unwrap().starts(), &[1]);

        // The start `i + (MAX_DIMENSION_EXTENT - 1)` of a masked window reaches `MAX_DIMENSION_EXTENT` at the last
        // point of a grid of two points, which is `usize::MAX` on targets narrower than 64 bits. The proof must keep
        // that inclusive maximum there, because its exclusive upper bound does not fit `usize`. A window without
        // elements that starts there is valid, while a window of one element would end beyond `MAX_DIMENSION_EXTENT`.
        let shifted_mapping = |block_extent: usize| {
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(2)).unwrap());
            let offset_value = DimensionValue::constant(MAX_DIMENSION_EXTENT - 1).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let coordinate = builder.add_input(coordinate_type.clone().into());
            let start_operation = DimensionAddOperation::new(&coordinate_type, offset_value.r#type().as_ref()).unwrap();
            let offset = builder.add_constant(ArrayIrValue::Dimension(offset_value));
            let start = builder.add_instruction(start_operation, vec![], vec![coordinate, offset], None).unwrap()[0];
            BlockMapping::new(
                builder.build(vec![start], vec![Placeholder], vec![Placeholder]).unwrap(),
                vec![block_extent],
                BoundaryPolicy::Masked,
            )
            .unwrap()
        };

        let one_element = Shape::new(vec![Dimension::Static(1)]);
        let empty_masked = shifted_mapping(0);
        assert!(empty_masked.has_total_windows(&one_element));
        assert!(empty_masked.has_total_windows_for_grid(&[Dimension::Static(2)], &one_element));

        for coordinate in 0..2 {
            assert_eq!(
                empty_masked.evaluate(&inputs(&empty_masked, &[coordinate]), &[1]).unwrap().starts(),
                &[MAX_DIMENSION_EXTENT - 1 + coordinate],
            );
        }

        let unit_masked = shifted_mapping(1);
        assert!(!unit_masked.has_total_windows(&one_element));
        assert!(unit_masked.has_total_windows_for_grid(&[Dimension::Static(1)], &one_element));
        assert!(!unit_masked.has_total_windows_for_grid(&[Dimension::Static(2)], &one_element));
        assert_eq!(
            unit_masked.evaluate(&inputs(&unit_masked, &[0]), &[1]).unwrap().starts(),
            &[MAX_DIMENSION_EXTENT - 1],
        );
        assert_eq!(
            unit_masked.evaluate(&inputs(&unit_masked, &[1]), &[1]),
            Err(BlockMappingError::WindowLimitOverflow { axis: 0, start: MAX_DIMENSION_EXTENT, block_extent: 1 }),
        );

        // A trailing input that no grid extent narrows keeps its declared unbounded type, so the start
        // `i + (prefetch % 2)` is still narrowed through the remainder.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(8)).unwrap());
        let prefetch_type = DimensionType::new("prefetch", DimensionBounds::unbounded());
        let two_value = DimensionValue::constant(2).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let prefetch = builder.add_input(prefetch_type.clone().into());
        let parity_operation = DimensionRemOperation::new(&prefetch_type, two_value.r#type().as_ref()).unwrap();
        let two = builder.add_constant(ArrayIrValue::Dimension(two_value));
        let parity = builder.add_instruction(parity_operation, vec![], vec![prefetch, two], None).unwrap()[0];
        let ArrayIrType::Dimension(parity_type) = builder.atoms()[parity.index()].r#type().into_owned() else {
            unreachable!()
        };
        let start_operation = DimensionAddOperation::new(&coordinate_type, &parity_type).unwrap();
        let start = builder.add_instruction(start_operation, vec![], vec![coordinate, parity], None).unwrap()[0];
        let prefetched_parity = BlockMapping::new(
            builder.build(vec![start], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();

        let four_elements = Shape::new(vec![Dimension::Static(4)]);
        assert!(!prefetched_parity.has_total_windows(&four_elements));
        assert!(prefetched_parity.has_total_windows_for_grid(&[Dimension::Static(3)], &four_elements));
        assert!(!prefetched_parity.has_total_windows_for_grid(&[Dimension::Static(4)], &four_elements));

        for coordinate in 0..3 {
            for prefetch in [0, 1, MAX_DIMENSION_EXTENT] {
                assert!(prefetched_parity.evaluate(&inputs(&prefetched_parity, &[coordinate, prefetch]), &[4]).is_ok());
            }
        }
    }

    #[test]
    fn test_block_mapping_affine_axes() {
        let scalar = BlockMapping::new(identity_program(0), vec![], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(scalar.affine_axes(), Some(vec![]));

        // Shifted, strided, constant offset, repeated axis, and combined same input expressions are recognized.
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(Some(8)).unwrap());
        let one_value = DimensionValue::constant(1).unwrap();
        let two_value = DimensionValue::constant(2).unwrap();
        let three_value = DimensionValue::constant(3).unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let one_type = one_value.r#type().into_owned();
        let one_instruction =
            builder.add_instruction(ConstantOperation::new(one_value), vec![], vec![], None).unwrap()[0];
        let shifted = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &one_type).unwrap(),
                vec![],
                vec![coordinate, one_instruction],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(shifted_type) = builder.atoms()[shifted.index()].r#type().into_owned() else {
            unreachable!()
        };

        let two = builder.add_constant(ArrayIrValue::Dimension(two_value.clone()));
        let scaled = builder
            .add_instruction(
                DimensionMulOperation::new(two_value.r#type().as_ref(), &shifted_type).unwrap(),
                vec![],
                vec![two, shifted],
                None,
            )
            .unwrap()[0];
        let ArrayIrType::Dimension(scaled_type) = builder.atoms()[scaled.index()].r#type().into_owned() else {
            unreachable!()
        };

        let combined = builder
            .add_instruction(
                DimensionAddOperation::new(&scaled_type, &coordinate_type).unwrap(),
                vec![],
                vec![scaled, coordinate],
                None,
            )
            .unwrap()[0];
        let three = builder.add_constant(ArrayIrValue::Dimension(three_value));
        let affine = BlockMapping::new(
            builder.build(vec![scaled, combined, three], vec![Placeholder], vec![Placeholder; 3]).unwrap(),
            vec![4, 4, 2],
            BoundaryPolicy::Masked,
        )
        .unwrap();

        assert_eq!(
            affine.affine_axes(),
            Some(vec![
                AffineWindowAxis::new(2, Some((0, NonZeroUsize::new(2).unwrap()))),
                AffineWindowAxis::new(2, Some((0, NonZeroUsize::new(3).unwrap()))),
                AffineWindowAxis::new(3, None),
            ]),
        );

        // Axes with several inputs (e.g., `i + j`), quadratic terms (e.g., `i * i`), non-affine operations (e.g.,
        // `i - 0`), and dead instructions all return `None`.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let first = builder.add_input(coordinate_type.clone().into());
        let second = builder.add_input(coordinate_type.clone().into());
        let sum = builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &coordinate_type).unwrap(),
                vec![],
                vec![first, second],
                None,
            )
            .unwrap()[0];

        let two_inputs = BlockMapping::new(
            builder.build(vec![sum], vec![Placeholder; 2], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(two_inputs.affine_axes(), None);

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let square = builder
            .add_instruction(
                DimensionMulOperation::new(&coordinate_type, &coordinate_type).unwrap(),
                vec![],
                vec![coordinate, coordinate],
                None,
            )
            .unwrap()[0];

        let quadratic = BlockMapping::new(
            builder.build(vec![square], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(quadratic.affine_axes(), None);

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        let zero_value = DimensionValue::constant(0).unwrap();
        let zero = builder.add_constant(ArrayIrValue::Dimension(zero_value.clone()));
        let difference = builder
            .add_instruction(
                DimensionSubOperation::new(&coordinate_type, zero_value.r#type().as_ref()).unwrap(),
                vec![],
                vec![coordinate, zero],
                None,
            )
            .unwrap()[0];

        let subtraction = BlockMapping::new(
            builder.build(vec![difference], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(subtraction.affine_axes(), None);

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let coordinate = builder.add_input(coordinate_type.clone().into());
        builder
            .add_instruction(
                DimensionAddOperation::new(&coordinate_type, &coordinate_type).unwrap(),
                vec![],
                vec![coordinate, coordinate],
                None,
            )
            .unwrap();

        let dead_instruction = BlockMapping::new(
            builder.build(vec![coordinate], vec![Placeholder], vec![Placeholder]).unwrap(),
            vec![1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        assert_eq!(dead_instruction.affine_axes(), None);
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

    #[test]
    fn test_affine_window_axis() {
        let constant = AffineWindowAxis::new(7, None);
        assert_eq!(constant.offset, 7);
        assert_eq!(constant.term, None);
        assert_eq!(constant.input(), None);
        assert_eq!(constant.stride(), 0);

        let stride = NonZeroUsize::new(4).unwrap();
        let affine = AffineWindowAxis::new(3, Some((2, stride)));
        assert_eq!(affine.offset, 3);
        assert_eq!(affine.term, Some((2, stride)));
        assert_eq!(affine.input(), Some(2));
        assert_eq!(affine.stride(), 4);
        assert_ne!(affine, constant);
    }
}
