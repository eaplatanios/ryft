//! Forward and reverse mode differentiation of kernel definitions.
//!
//! Every transform in this module takes a [`VerifiedKernel`] and derives ordinary [`KernelDefinition`]s over the
//! same grid points. They can be verified, interpreted and transformed again. A compiler accepts them under the same
//! conditions as any other definition, so an operation that the derivative introduces may be unsupported. A tangent
//! has the windows of its primal, and so does a cotangent unless grid points [share elements](#shared-elements).
//! The transforms differ in the arrays that cross the call boundary.
//!
//! For example, consider a kernel that squares windows of two elements, where `dx` and `dy` are the tangents of `x` and
//! `y`, and `cx` and `cy` are their cotangents. The following table shows the inputs and outputs of each call and what
//! the grid point `i` stores:
//!
//! ```text
//! ┌────────────────────────┬────────┬─────────┬──────────────────────────────────────────────┐
//! │ Kernel                 │ Inputs │ Outputs │ Stores at Grid Point `i` with `w = 2i..2i+2` │
//! ├────────────────────────┼────────┼─────────┼──────────────────────────────────────────────┤
//! │ original               │ x      │ y       │ y[w] = x[w] * x[w]                           │
//! │ `jvp(&[0])`            │ x, dx  │ y, dy   │ y[w] = x[w] * x[w], dy[w] = 2 * x[w] * dx[w] │
//! │ `pushforward(&[0])`    │ x, dx  │ dy      │ dy[w] = 2 * x[w] * dx[w]                     │
//! │ `pullback(&[0], &[0])` │ x, cy  │ cx      │ cx[w] = 2 * x[w] * cy[w]                     │
//! └────────────────────────┴────────┴─────────┴──────────────────────────────────────────────┘
//! ```
//!
//! The pushforward and the pullback are derived in steps, and each step is available on its own.
//! A [pullback](VerifiedKernel::pullback) is the [transpose](VerifiedKernel::transpose) of a
//! [pushforward](VerifiedKernel::pushforward), which in turn is the part of a [JVP](VerifiedKernel::jvp)
//! that computes tangents.
//!
//! ```text
//! ┌──────────┐ forward rules ┌─────┐ keep the tangents ┌─────────────┐ transpose ┌──────────┐
//! │ original ├──────────────▶│ JVP ├──────────────────▶│ pushforward ├──────────▶│ pullback │
//! └──────────┘               └─────┘                   └─────────────┘           └──────────┘
//! ```
//!
//! By default, the pullback computes the primal values it needs. If the forward kernel already stores some of them,
//! [`VerifiedKernel::pullback_with_saved_outputs`] can take them as additional inputs. The substitution happens after
//! the JVP so the tangent computation still accounts for how those values depend on the inputs.
//!
//! When an enclosing kernel visits the tiles itself, use [`KernelDefinition::inline_pullback_for_accumulation`] to
//! differentiate one whole tile at a time. For example, the pullback of a weighted sum returns cotangents for both the
//! weights and the values. The caller can pass the first directly to the pullback of the kernel that computes the
//! weights and accumulate the second across visits.
//!
//! # Bodies as Programs over Values
//!
//! A kernel body stores its results through references, whereas a derivative rule needs to know which values its
//! outputs depend on. The pushforward and the transpose therefore rewrite the body of one grid point as a program that
//! returns the final contents of its output windows. Every output window starts from zeros there. This does not change
//! the result because [verification](crate::initialization) proves that a body initializes each output element before
//! reading it and that it initializes the whole window. Only the later steps of a [carry axis](#carry-axes) can read
//! what another step stored. Inputs that are not differentiated keep their references, so a load of a small part of a
//! large window stays a small load, unless the window may extend past its array or the load is in a loop or a condition
//! that the transpose cannot split. After the transform, the new body loads the windows that it needs, evaluates the
//! program and stores or adds each result.
//!
//! A body can also load tiles of a whole array. If such an input is differentiated, then the start of the tile first
//! moves into the window of the input. The tangent and the cotangent of the input use the same window, so a pullback
//! stores each tile of the cotangent where the original kernel loaded that tile. The arrays that cross the call
//! boundary do not change. For example, this is what happens to a kernel that squares tiles of `x`.
//!
//! ```text
//! ┌───────────┬───────────────┬─────────────────────┬────────────────┐
//! │ Kernel    │ Window of `x` │ Load                │ Window of `cx` │
//! ├───────────┼───────────────┼─────────────────────┼────────────────┤
//! │ original  │ `x`           │ `x_tiles.load([i])` │                │
//! │ rewritten │ `x[2i..2i+2]` │ `x.load()`          │                │
//! │ pullback  │ `x[2i..2i+2]` │ `x.load()`          │ `cx[2i..2i+2]` │
//! └───────────┴───────────────┴─────────────────────┴────────────────┘
//! ```
//!
//! The last window may extend past its array. The program then sees a block with zeros in place of the missing
//! elements, and the pullback does not store the cotangents of these zeros. If a load supplies another padding value,
//! then the program selects that value where the window is not valid, so it only affects the primal computation.
//! However, a body can combine the padding with valid elements (e.g., in a sum). If such a body has an infinite
//! derivative at the padding value (e.g., the logarithm at 0), then the derivatives of the valid elements can be NaN,
//! as for a padded array outside of a kernel. Choose a padding value at which the body has a finite derivative.
//!
//! # Supported Bodies
//!
//! A JVP supports array IR as well as tile and masked loads and stores that are not atomic. It supports loops and
//! conditions with the same accesses. Loop conditions may read references but must leave their contents unchanged.
//!
//! The pushforward and the transpose support array IR, tile loads, masked loads, masked stores and window masks with
//! the following limits. The errors name the input or the operation that causes them.
//!
//!   - **Tiles of a Differentiated Input:** If the body loads tiles from such an input, then it cannot access the input
//!     in another way. For tiles at positions computed from the grid coordinates, a padding value other than
//!     zero is unsupported if the tiles need [several windows](#shared-elements). A transpose that is not part of
//!     a pullback does not support it for [leading axes](#shared-elements) either.
//!   - **Tiles at Dynamic Positions:** The body can load tiles directly or in a loop, including at positions read
//!     from a table. Use a single tile shape and boundary policy per input. The source must be the whole array,
//!     the padding must be invariant with zero tangent, and a loop must have no runtime checks. Move tile loads
//!     out of nested loops and conditions.
//!   - **Tiles of Other Inputs:** The body can load any tiles, including those that start at a loop counter or at an
//!     index from another array, as long as their position does not depend on a differentiated input.
//!   - **Loops and Conditions:** Some loads work in a loop or a condition only if none of its computations depend on a
//!     differentiated input and it does not access an output. These include window masks and masked loads
//!     that replace elements outside of the array with a value other than zero. Move them out of the loop or the
//!     condition otherwise, or unroll the loop with `#[unroll]`. A transpose can pass a cotangent through an
//!     [additive loop](ryft_core::WhileOperation) with a scalar predicate. For other updates, use a `for` loop with
//!     a fixed number of iterations and `#[unroll]`.
//!   - **Row Lookups:** For a lookup inside a loop, use a tile load instead of `table.dynamic_index(0, row)`.
//!     A transpose supports `dynamic_index` in a condition, but its kernel then updates an array at a dynamic
//!     position, which no GPU compiler accepts. Load the row before the condition to avoid this.
//!   - **Outputs:** Tile accesses and masked swaps are unsupported, as are masked loads in a loop or a condition from
//!     an output window that may extend past its array. If the result depends on the window mask of an output, then
//!     that output must have a tangent and, in a transpose, be selected.
//!   - **Other Operations:** Scratch, asynchronous copies, tiled and masked atomic updates and operations of a compiler
//!     are unsupported.
//!
//! The pushforward and the transpose keep the runtime checks of the body. If several checks fail, then the new kernel
//! can report another one than the original kernel.
//!
//! # Carry Axes
//!
//! The steps of a [carry axis](crate::initialization#carry-axes) share an output window. The pushforward
//! and the transpose support this if every step after the first one only adds to the window, as in the
//! [tiled matrix product](crate#declaring-a-grid) `y = a · b`. The contents after step `k` are then `y + g(k)` for the
//! contents `y` before it, and starting the step from zeros gives `g(k)`. The new kernels therefore start every step
//! from zeros and add up the results. For the matrix product, the pushforward does this along the same axis `k`, while
//! the pullback for `a` finds that the grid points along `j` [share elements](#shared-elements) of `a`.
//!
//! ```text
//! ┌─────────────┬──────────────────────────────────┬───────────┐
//! │ Kernel      │ Grid Point `(i, j, k)`           │ Sum Along │
//! ├─────────────┼──────────────────────────────────┼───────────┤
//! │ original    │ y[i, j]  += a[i, k]  · b[k, j]   │ k         │
//! │ pushforward │ dy[i, j] += da[i, k] · b[k, j]   │ k         │
//! │ pullback    │ ca[i, k] += cy[i, j] · b[k, j]ᵀ  │ j         │
//! └─────────────┴──────────────────────────────────┴───────────┘
//! ```
//!
//! The first step can initialize the window with any value (e.g., `if k == 0 { y.store(bias.load()) }`). The condition
//! can compare the coordinate with constants in any way that gives the same result for all later steps (e.g., `k < 1`).
//! The later steps can use `accumulate`, or `store` the loaded contents plus or minus another value. A loop that adds
//! to the window must be unrolled with `#[unroll]`. The pushforward and transpose reject a kernel whose later steps
//! use the contents in another way (e.g., scale or overwrite them, compute a maximum, store them to a second output,
//! or add to a row whose index comes from an array). They also reject a sequential axis if verification must enumerate
//! the grid to compare the windows of an output, because its steps may then share windows in other ways.
//!
//! A fused JVP follows the original writes. For example, a branch that initializes the output when `k == 0` also
//! initializes its tangent, and subsequent steps can accumulate into both windows.
//!
//! # Shared Elements
//!
//! Several grid points can read the same element of an input, and all of them contribute to its cotangent. For example,
//! consider the outer product `y[i, j] = x[i] * w[j]` with a grid point for each element of `y`. Every grid point
//! `(i, j)` computes the block `w[j] * cy[i, j]` for `cx[i]`, and the cotangent is the sum of these blocks over `j`.
//!
//! ```text
//!     w  = [3, 5, 7]                 j = 0   j = 1   j = 2
//!     cy = [[1, 10, 100],    i = 0       3      50     700   ──▶  cx[0] =  753
//!           [2, 20, 200]]    i = 1       6     100    1400   ──▶  cx[1] = 1506
//! ```
//!
//! A transpose looks for grid axes along which the windows of a selected input can share elements, such as `j` for `x`.
//! It then uses the first strategy in this table that applies to the input:
//!
//! ```text
//! ┌──────────────┬───────────────────────────────┬──────────────────────────┬─────────────────────┐
//! │ Strategy     │ Applies If                    │ Grid Point `(i, j)`      │ After the Call      │
//! ├──────────────┼───────────────────────────────┼──────────────────────────┼─────────────────────┤
//! │ store        │ no two grid points share an   │ cx[i] = block            │                     │
//! │              │ element                       │                          │                     │
//! │ leading axes │ an array with a separate `cx` │ partial[j, i] = block    │ cx = partial.sum(0) │
//! │              │ for each `j` is small enough  │                          │                     │
//! │ carry axis   │ all points along `j` have the │ cx[i] = block if j == 0  │                     │
//! │              │ same window                   │ cx[i] += block otherwise │                     │
//! └──────────────┴───────────────────────────────┴──────────────────────────┴─────────────────────┘
//! ```
//!
//! Leading axes keep all grid points parallel but need memory for the partial cotangents. For each window of an input,
//! these can take at most as many bytes as all arrays that the transpose takes and returns. This limits every window
//! separately and not their total. If they need more, then the largest of the shared axes becomes a
//! [carry axis](crate::initialization#carry-axes), whose steps run in order, and any others remain leading axes. The
//! transpose rejects the input if that is not possible or still needs too much memory. Inputs with different carry axes
//! need separate kernels. A transpose is therefore a [`KernelTranspose`], which consists of one or more kernels and the
//! array operations that combine their outputs.
//!
//! The steps of a carry axis add up in ascending order. The sum over leading axes is an ordinary array reduction whose
//! order the backend chooses, so the two strategies can round differently.
//!
//! If a grid point loads several slices of an input, then their cotangents add up as well. The kernel stores each of
//! them to its slice of the output window, or adds it to the contents if an earlier one shares elements with it. It
//! first stores zeros to the window if some elements would otherwise have no value, for example because the slices
//! leave a gap or because the position of a slice is an index from another array.
//!
//! Tiles share the smallest window that contains them if their positions differ only along axes on which all of them
//! are constant (e.g., the tiles `[i, 0]`, `[i, 1]` and `[i, 2]` that an unrolled loop loads). They are then slices of
//! this window. Other tiles (e.g., `[i]` and `[i + 1]`) have separate windows. The kernel has an output for each of
//! these windows, and the outputs add up after the call. Write a stencil over a large array with such tiles, because
//! a single window that overlaps those of other grid points needs a leading axis for every grid axis.
//!
//! A tile selected using a table or loop counter can overlap another tile in the same iteration, a later iteration
//! or another grid point. The transpose adds each contribution to a zero-initialized read-write parameter
//! using [`TileStoreOperation::with_reduce_sum`](crate::TileStoreOperation::with_reduce_sum). The order can vary,
//! so the last bits of the sum can differ between runs. The kernel keeps the cotangent of an invariant value
//! (e.g., a query shared across iterations) in the loop and writes it once.
//!
//! These tile additions require `F32` accumulation. For `BF16` and `F16`, the transpose preserves the conversions
//! in the derivative of each operation, widens each contribution for the sum and converts the result back after
//! combining the windows. The read-write parameter prevents a second derivative through this kernel.
//!
//! If the grid does not read an input completely, then no grid point stores the cotangents of the elements that it
//! skips. The kernel then adds to an array of zeros that the caller supplies, for which it has a read-write parameter.
//! It does the same if [verification](crate::initialization) cannot prove that the grid covers the input or that the
//! first step along a carry axis initializes each window.
//!
//! The kernels of a transpose can be differentiated again if they have no read-write parameters. The exception is a
//! kernel that adds to a row with an index from another array along a [carry axis](#carry-axes), which is how the
//! transpose of a table lookup can accumulate the cotangent of the table.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, ArrayType, DataType};
//! # use ryft_macros::kernel;
//!
//! // This example depends on `ryft-kernels` directly rather than through the `ryft` facade and thus the `crate =`.
//! #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0].div_ceil(2)))]
//! fn square(
//!     #[input(data_type = F32, rank = 1, block = [2], index = [i])]
//!     x: &Array,
//!     #[output(data_type = F32, shape = [x.shape()[0]], block = [2], index = [i])]
//!     y: &mut Array,
//! ) {
//!     let value = x.load();
//!     y.store(value * value);
//! }
//!
//! let definition = square::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
//! let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
//!
//! // The grid has two points, which is also the limit that we pass to the interpreter.
//! let x = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
//! let cotangent = Array::vector(vec![1f32, 1., 1., 10.]).unwrap();
//! assert_eq!(
//!     pullback.interpret(vec![x, cotangent], 2),
//!     Ok(vec![Array::vector(vec![2f32, 4., 6., 80.]).unwrap()]),
//! );
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayType, Concretizable, Context, DifferentiableOperation,
    DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual, DifferentiationError,
    DifferentiationPolicy, DifferentiationRule, Dimension, ElementwiseDerivativeAlignment, MaybeZero,
    MemberDifferentiableOperation, Operation, OperationPayloadProjection, ProgramError, ReferenceAccessMode,
    ReferenceEffect, RegionRef, ResidualZeroProvider, Type, Typed, TypedProgram, ValueId, ValueProjection,
    WhileOperation, Zero, validated_reference_access_descriptors,
};

use crate::authoring::KernelCallContext;
use crate::calls::{KernelCallOperation, KernelDefinition, KernelError};
use crate::compilation::VerifiedKernel;
use crate::contracts::KernelEffects;
use crate::grids::GridExecution;
use crate::initialization::{RegionRefKernelForwardingExtension, WindowQualification};
use crate::mappings::BoundaryPolicy;
use crate::normalization::{
    NormalizedKernel, ValueProgram, parameter_positions, rewrite_region, stage, with_saved_outputs,
};
use crate::operations::{KernelExtension, KernelOperation, NoKernelExtension};
use crate::transforms::KernelTransformError;
use crate::transposition::KernelTranspose;
use crate::validation::KernelParameterAccess;

impl<Extension: KernelExtension> VerifiedKernel<'_, Extension> {
    /// Returns a kernel that computes this kernel's outputs and their Jacobian-Vector Product (JVP) in one launch.
    /// The body uses the [forward rules](ryft_core::Program::jvp_with_respect_to) of its array and reference
    /// operations. Each tangent parameter has the grid and window mapping of its primal.
    ///
    /// The call takes all primal inputs in their original order, then the tangents of the inputs selected by
    /// `input_indices`, in selection order. It returns all primal outputs followed by their tangents in output order.
    /// Arrays with zero differential space (e.g., integers) have no tangent slot on either side. An inexact output
    /// retains its tangent slot even when independent of the selected inputs.
    ///
    /// A tiled body can combine array operations, dimension arithmetic and comparisons with reference reads, writes,
    /// window masks and non-atomic tile or masked loads and stores. Its padding can carry a tangent only if the
    /// reference has a tangent too. Loops and conditions can use these same operations. Each loop computes its
    /// tangents alongside its primal state, so its condition may read references but cannot write to them.
    ///
    /// Like any new definition, the result needs [verification](KernelDefinition::verify) before compilation.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct positions among the call inputs, excluding write-only parameters. An empty
    ///     selection computes zero tangents.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] for invalid selections, read-write parameters, or effects outside
    /// local reference state. Returns [`KernelTransformError::Differentiation`] if a forward rule fails and
    /// [`KernelTransformError::Kernel`] if the differentiated body or its call is invalid.
    pub fn jvp(&self, input_indices: &[usize]) -> Result<KernelDefinition<Extension>, KernelTransformError> {
        self.validate_differentiation(false)?;

        let definition = self.definition();
        let call = definition.operation();

        // The body takes a reference for every parameter, including the fresh results. Select their tangent references
        // too, so a write to a result also writes its tangent, even for a constant result.
        let (inputs, outputs) = parameter_positions(call);

        validate_selection("input", input_indices, inputs.len())?;

        let mut parameters = call.parameters().to_vec();
        let mut tangents = Vec::new();
        for index in input_indices.iter().map(|&input| inputs[input]).chain(outputs) {
            let parameter = &call.parameters()[index];
            let tangent = parameter.r#type().tangent()?;
            if !tangent.is_zero_space() {
                parameters.push(parameter.clone().with_type(tangent)?);
                tangents.push(index);
            }
        }

        // A body expressed entirely in array IR can use all its forward rules, including structured control flow.
        // For tile operations keep the kernel family so tangent accesses use the original starts and masks.
        let body = definition.body();
        let jvp = if body
            .regions()
            .iter()
            .flat_map(|region| region.instructions())
            .all(|instruction| matches!(instruction.operation(), KernelOperation::Portable(_)))
        {
            let body = body
                .map_operations(|operation| match operation {
                    KernelOperation::Portable(operation) => Ok(operation.clone()),
                    _ => unreachable!("the body contains only array IR operations"),
                })
                .map_err(KernelError::from)?;
            fused_jvp(&body, |body| body.jvp_with_respect_to(&tangents))?
                .map_operations(|operation| Ok(KernelOperation::Portable(operation.clone())))
                .map_err(KernelError::from)?
        } else {
            let body = body
                .map_operations(|operation| {
                    operation.clone().map_extension::<NoKernelExtension>(|_| {
                        Err(ProgramError::UnsupportedOperation {
                            message: format!("kernel differentiation does not support `{}`", operation.name()),
                        })
                    })
                })
                .map_err(KernelError::from)?;
            let jvp = fused_jvp(&body, |body| body.jvp_with_respect_to(&tangents))?;
            tangent_window_masks(&jvp, &tangents)
                .map_err(KernelError::from)?
                .map_operations(|operation| Ok(operation.clone().with_extension()))
                .map_err(KernelError::from)?
        };

        let operation = KernelCallOperation::from_parts(
            call.grid().clone(),
            parameters,
            call.coordinate_types().to_vec(),
            Vec::new(),
        )?;

        // The core JVP appends tangent references after all primal inputs. A kernel takes all references before
        // its grid coordinates, which belong to the primal body and have no tangents.
        let mut inputs = (0..jvp.input_count()).collect::<Vec<_>>();
        inputs[call.parameters().len()..].rotate_right(tangents.len());
        let body = jvp.with_boundary(&inputs, &[]).map_err(KernelError::from)?;

        Ok(KernelDefinition::new(operation, body)?)
    }

    /// Returns a kernel that computes only the tangents of this kernel's outputs. It performs the primal work that the
    /// tangents depend on but does not return any primal output.
    ///
    /// The call takes all primal inputs in their original order, even those that the tangents do not depend on, then
    /// the tangents of the inputs selected by `input_indices`, in selection order. It returns the tangents in output
    /// order. As in [`Self::jvp`], arrays with zero differential space (e.g., integers) have no tangent slot on either
    /// side, and an inexact output that is independent of the selected inputs has a zero tangent.
    ///
    /// Refer to the [module documentation](self) for the supported bodies and the requirements on the grid. If the body
    /// loads tiles of a selected input that share a window, then the input and its tangent have that window in the
    /// result. Like any new definition, the result needs [verification](KernelDefinition::verify) before compilation.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct positions among the call inputs, excluding write-only parameters.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] for an invalid selection, read-write parameters, effects other
    /// than runtime checks and local reference state, if verification does not recognize the output windows along a
    /// sequential grid axis, or if a selected input has unsupported tile accesses. Returns
    /// [`KernelTransformError::Differentiation`] if an operation has no forward rule. Returns
    /// [`KernelTransformError::Kernel`] if the body applies an unsupported operation, which the error names,
    /// or if a step of a [carry axis](self#carry-axes) does not only add to its output window.
    #[inline]
    pub fn pushforward(&self, input_indices: &[usize]) -> Result<KernelDefinition<Extension>, KernelTransformError> {
        self.pushforward_with_saved_outputs(input_indices, &[])
    }

    /// Supplies selected primal results as known inputs of the linear program. Only the tangent inputs that follow them
    /// participate in transposition.
    fn pushforward_with_saved_outputs(
        &self,
        input_indices: &[usize],
        saved_outputs: &[usize],
    ) -> Result<KernelDefinition<Extension>, KernelTransformError> {
        self.validate_output_windows()?;

        let call = self.definition().operation();
        let (inputs, outputs) = parameter_positions(call);
        validate_selection("input", input_indices, inputs.len())?;
        let selected = differentiable_positions(input_indices.iter().copied(), call, &inputs)?;
        let output_positions = differentiable_positions(0..outputs.len(), call, &outputs)?;

        // A saved block has to contain the entire value computed at this grid point. A masked store can
        // discard elements and a carry holds the sum of several grid points instead.
        validate_selection("saved output", saved_outputs, outputs.len())?;
        for &index in saved_outputs {
            let output = &call.parameters()[outputs[index]];
            let windows = WindowQualification::new(call.grid(), output, true);
            if output.mapping().boundary_policy() != BoundaryPolicy::InBounds
                || windows.carry_axis(output.access()).is_some()
            {
                return Err(KernelTransformError::Unsupported {
                    message: format!(
                        "saving kernel output {index} requires an in-bounds window that no other grid point updates",
                    ),
                });
            }
        }

        // A saved value and a tangent both use the windows of their primals.
        let kernel = NormalizedKernel::new(self.definition(), &selected)?;
        let primal_type = |index: usize| call.parameters()[index].r#type();
        let primals = inputs.iter().map(|&index| Ok(kernel.input(index, primal_type(index).into_owned())?));
        let saved = saved_outputs.iter().map(|&output| {
            let index = outputs[output];
            Ok(kernel.input(index, primal_type(index).into_owned())?)
        });
        let tangents = selected
            .iter()
            .map(|&input| Ok(kernel.input(inputs[input], primal_type(inputs[input]).tangent()?)?));
        let new_inputs = primals.chain(saved).chain(tangents).collect::<Result<Vec<_>, KernelTransformError>>()?;
        let (windows, output_windows) = parameter_positions(kernel.call());
        let new_outputs = output_positions
            .iter()
            .map(|&output| {
                let window = output_windows[output];
                let primal = &kernel.call().parameters()[window];
                Ok((window, primal.clone().with_type(primal.r#type().tangent()?)?))
            })
            .collect::<Result<Vec<_>, KernelTransformError>>()?;

        let selected_windows = selected
            .iter()
            .flat_map(|&input| kernel.windows(inputs[input]))
            .map(|window| windows.binary_search(&window).unwrap())
            .collect::<Vec<_>>();
        let values = kernel.value_program(&[]).map_err(KernelError::from)?;
        let jvp = fused_jvp(&values, |values| values.jvp_with_respect_to(&selected_windows))?;

        // Move the saved values and then the tangents in front of the grid coordinates and separate loads.
        let jvp = with_saved_outputs(jvp, saved_outputs).map_err(KernelError::from)?;
        let saved_start = jvp.input_count() - saved_outputs.len();
        let tangent_start = saved_start - selected_windows.len();
        let boundary = (0..windows.len())
            .chain(saved_start..jvp.input_count())
            .chain(tangent_start..saved_start)
            .chain(windows.len()..tangent_start)
            .collect::<Vec<_>>();
        let tangents = (values.output_count()..jvp.output_count()).collect::<Vec<_>>();
        let values = jvp.with_boundary(&boundary, &tangents).map_err(KernelError::from)?;

        Ok(kernel.with_value_program(call.grid().clone(), &new_inputs, &new_outputs, &values)?)
    }

    /// Returns the transpose of this kernel, which must be linear in the inputs selected by `input_indices`. The other
    /// inputs are constants of the linear map. The transpose maps cotangents of the outputs to cotangents of the
    /// selected inputs.
    ///
    /// The result takes the inputs that are not selected in their original order, then the cotangents of the outputs
    /// selected by `output_indices`, in selection order. It returns the cotangents of the selected inputs, in selection
    /// order. An output that is not selected has a zero cotangent. For example, consider a kernel that computes
    /// `y = a * u + b * v` and `z = c * v` from the inputs `a`, `u`, `b`, `v` and `c`, where `cy` is the
    /// cotangent of `y`:
    ///
    /// ```text
    /// kernel                              (a, u, b, v, c) ──▶ (y, z)
    /// kernel.transpose(&[3, 1], &[0])     (a, b, c, cy)   ──▶ (b * cy, a * cy)
    /// ```
    ///
    /// Arrays with zero differential space (e.g., integers) have no cotangent slot on either side. If such an input is
    /// selected, it remains among the inputs that are not selected because the body may depend on its value.
    ///
    /// The forward rules are not involved, and each operation decides whether it can be transposed. A term that does
    /// not depend on the selected inputs has no effect on the result, so an affine kernel has the transpose of its
    /// linear part. An operation whose derivative is zero everywhere (e.g., `sign` or a cast to an integer) counts as
    /// constant. A loop can compute the input of such an operation because no cotangent passes through the loop.
    /// The body and the grid must satisfy the requirements of [`Self::pushforward`].
    ///
    /// If several grid points read the same element of a selected input, then the transpose can need several kernels
    /// and additional array operations. Refer to the [module documentation](self#shared-elements) for the strategies
    /// that it chooses from. All kernels of the result are verified with the
    /// [limit](KernelDefinition::verify_with_limit) of this kernel.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct positions among the call inputs, excluding write-only parameters.
    ///   - `output_indices`: Distinct positions among the call outputs.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTransformError::Unsupported`] for invalid selections, read-write parameters, effects other
    /// than runtime checks and local reference state, if verification does not recognize the output windows along a
    /// sequential grid axis, if a selected input has unsupported tile accesses,
    /// if the partial cotangents of a selected input would need too much memory, or if checking their windows
    /// exceeds the verification limit of this kernel. Returns
    /// [`KernelTransformError::Differentiation`] if an operation cannot be transposed (e.g., because it is not linear
    /// in the selected inputs) and [`KernelTransformError::Kernel`] if the body applies an unsupported operation.
    /// Both errors name the operation. Also returns [`KernelTransformError::Kernel`] if a step of a
    /// [carry axis](self#carry-axes) does not only add to its output window, and other errors of
    /// [`KernelDefinition::verify_with_limit`] for the new kernels.
    #[inline]
    pub fn transpose(
        &self,
        input_indices: &[usize],
        output_indices: &[usize],
    ) -> Result<KernelTranspose<Extension>, KernelTransformError> {
        self.validate_output_windows()?;
        self.definition().transposed(input_indices, output_indices, input_indices, self.maximum_programs())
    }

    /// Returns a computation that maps cotangents of this kernel's outputs to cotangents of its inputs at a given
    /// primal input. In other words, it computes the Vector-Jacobian Product (VJP). Its kernels equal those of the
    /// [transpose](Self::transpose) of the [pushforward](Self::pushforward) with respect to its tangents, including
    /// their [semantic keys](KernelDefinition::semantic_key).
    ///
    /// The result takes all primal inputs in their original order, even those that it does not depend on, then the
    /// cotangents of the outputs selected by `output_indices`, in selection order. It returns the cotangents of the
    /// inputs selected by `input_indices`, in selection order. An output that is not selected has a zero cotangent.
    /// Arrays with zero differential space (e.g., integers) have no cotangent slot on either side, even if selected.
    ///
    /// The kernels recompute the primal values that the cotangents depend on. Use [`Self::pullback_with_saved_outputs`]
    /// to reuse results from the forward call. The body must satisfy the requirements of both steps.
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct positions among the call inputs, excluding write-only parameters.
    ///   - `output_indices`: Distinct positions among the call outputs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::pushforward`] and [`Self::transpose`].
    #[inline]
    pub fn pullback(
        &self,
        input_indices: &[usize],
        output_indices: &[usize],
    ) -> Result<KernelTranspose<Extension>, KernelTransformError> {
        self.pullback_with_saved_outputs(input_indices, output_indices, &[])
    }

    /// Returns a [pullback](Self::pullback) that reuses selected outputs of the forward call.
    ///
    /// Supply the primal inputs, then the saved outputs in selection order, then the output cotangents. The saved
    /// values must come from the same forward call. Saving an output replaces uses of its value in the derivative.
    /// Its tangent still depends on the original inputs, so a saved output can also receive a cotangent. Only direct
    /// uses of the saved value are replaced. A derivative rule that computes a similar expression at a different
    /// precision still computes that expression.
    ///
    /// For example, a kernel that computes `y = numerator / denominator` can also return both sums. Saving them avoids
    /// summing the inputs again. Only the quotient receives a cotangent here.
    ///
    /// ```text
    /// forward(x)                              ──▶ (y, numerator, denominator)
    /// pullback_with_saved_outputs(&[0], &[0], &[1, 2])
    ///     (x, numerator, denominator, dy)     ──▶ (dx)
    /// ```
    ///
    /// # Parameters
    ///
    ///   - `input_indices`: Distinct input positions whose cotangents to return.
    ///   - `output_indices`: Distinct output positions whose cotangents to accept.
    ///   - `saved_outputs`: Distinct output positions whose values to reuse. An empty slice gives [`Self::pullback`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::pullback`]. Also returns [`KernelTransformError::Unsupported`] if a saved output
    /// index is invalid or repeated, or if the output uses masked windows or a carry axis.
    pub fn pullback_with_saved_outputs(
        &self,
        input_indices: &[usize],
        output_indices: &[usize],
        saved_outputs: &[usize],
    ) -> Result<KernelTranspose<Extension>, KernelTransformError> {
        let call = self.definition().operation();
        let (inputs, outputs) = parameter_positions(call);
        validate_selection("output", output_indices, outputs.len())?;

        // The pushforward returns only the outputs that have a tangent.
        let pushforward = self.pushforward_with_saved_outputs(input_indices, saved_outputs)?;
        let input_count = inputs.len() + saved_outputs.len();
        let tangents = (input_count..pushforward.operation().parameter_input_types().count()).collect::<Vec<_>>();
        let output_positions = differentiable_positions(0..outputs.len(), call, &outputs)?;
        let selected_outputs = output_indices
            .iter()
            .filter_map(|output| output_positions.binary_search(output).ok())
            .collect::<Vec<_>>();

        // Errors name the inputs of this kernel in place of their tangents.
        let input_positions = differentiable_positions(input_indices.iter().copied(), call, &inputs)?;

        pushforward.transposed(&tangents, &selected_outputs, &input_positions, self.maximum_programs())
    }

    /// Checks the requirements that all derivatives of a kernel share. `allows_assertions` specifies whether the body
    /// may contain runtime checks.
    fn validate_differentiation(&self, allows_assertions: bool) -> Result<(), KernelTransformError> {
        let call = self.definition().operation();
        if !call.aliases().is_empty() {
            return Err(KernelTransformError::Unsupported {
                message: "kernel differentiation does not support read-write parameters".to_owned(),
            });
        }

        match KernelEffects::from(self.effects()) {
            KernelEffects::Local => Ok(()),
            KernelEffects::OrderedAssertion if allows_assertions => Ok(()),
            KernelEffects::OrderedAssertion | KernelEffects::DeferredWork | KernelEffects::Unsupported(_) => {
                Err(KernelTransformError::Unsupported {
                    message: "kernel differentiation requires effects confined to the kernel's arrays".to_owned(),
                })
            }
        }
    }

    /// Checks that this kernel can be differentiated and that two of its grid points can share an output window only
    /// along a carry axis, so that its body can be rewritten as a program that returns the contents of these windows.
    fn validate_output_windows(&self) -> Result<(), KernelTransformError> {
        self.validate_differentiation(true)?;

        let call = self.definition().operation();
        let grid = call.grid();
        let has_sequential_axis = grid.axes().iter().any(|axis| {
            axis.execution() == GridExecution::Sequential && !matches!(axis.extent(), Dimension::Static(0 | 1))
        });
        let mut outputs =
            call.parameters().iter().filter(|parameter| parameter.access() == KernelParameterAccess::WriteOnly);

        match outputs.position(|output| {
            has_sequential_axis
                && matches!(WindowQualification::new(grid, output, true), WindowQualification::Enumerate)
        }) {
            None => Ok(()),
            Some(output) => Err(KernelTransformError::Unsupported {
                message: format!(
                    "kernel pushforwards and transposes support a sequential grid axis only if verification \
                     recognizes a tiling of every output, which is not the case for output {output}, so make the axis \
                     parallel or select the blocks of the output with `index`",
                ),
            }),
        }
    }
}

impl<C> DifferentiableOperation<C> for KernelOperation
where
    C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = Self>
        + Zero<C::Value>
        + KernelCallContext<NoKernelExtension>,
    C::Value: Concretizable<bool> + ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
    ArrayIrOperation<Array>: MemberDifferentiableOperation<C>,
{
    #[inline]
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        self.jvp_with_rule(DifferentiationRule::Jvp, context, driver, inputs)
    }

    #[inline]
    fn jvp_for_transpose<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        self.jvp_with_rule(DifferentiationRule::JvpForTranspose, context, driver, inputs)
    }
}

impl KernelOperation {
    /// Applies the selected `rule` of this operation, which belongs to a kernel body or to a program around it.
    fn jvp_with_rule<C, D, P>(
        &self,
        rule: DifferentiationRule,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError>
    where
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = Self>
            + Zero<C::Value>
            + KernelCallContext<NoKernelExtension>,
        C::Value:
            Concretizable<bool> + ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
        D: DifferentiationDriver<C>,
        P: DifferentiationPolicy<C>,
        ArrayIrOperation<Array>: MemberDifferentiableOperation<C>,
    {
        // A tile load's padding and a tile store's replacement play the same role in the JVP.
        let value = match self {
            Self::Portable(operation) => {
                return match rule {
                    DifferentiationRule::Jvp => operation.jvp_in_parent(context, driver, inputs),
                    DifferentiationRule::JvpForTranspose => {
                        operation.jvp_for_transpose_in_parent(context, driver, inputs)
                    }
                };
            }
            Self::Call(call) => {
                return call.jvp_in_family(self.clone(), context, driver, inputs, |call, body| {
                    KernelDefinition::new(call.clone(), body.to_program())
                });
            }
            Self::Composite(operation) => {
                return match rule {
                    DifferentiationRule::Jvp => operation.jvp(context, driver, inputs),
                    DifferentiationRule::JvpForTranspose => operation.jvp_for_transpose(context, driver, inputs),
                };
            }
            Self::CompositeTranspose(operation) => return operation.jvp(context, driver, inputs),
            Self::WindowMask(_) => return context.jvp_structural_operation(self.clone(), inputs),
            Self::TileLoad(operation) => 1 + operation.block_shape().len(),
            Self::TileStore(operation) if !operation.is_atomic() => 1 + operation.block_shape().len(),
            Self::MaskedLoad(_) => 2,
            Self::MaskedStore(_) => 1,
            Self::Scratch(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedSwap(_)
            | Self::MaskedAtomicAddUpdate(_)
            | Self::Extension(_) => {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("kernel differentiation does not support `{}`", self.name()),
                }
                .into());
            }
        };

        self.validate_region_count(driver.region_count())?;
        validated_reference_access_descriptors(self, inputs.len())?;

        let MaybeZero::Value(reference) = inputs[0].tangent() else {
            if matches!(inputs[value].tangent(), MaybeZero::Value(_)) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("`{}` requires a tangent reference for a live value tangent", self.name()),
                }
                .into());
            }
            return context.jvp_structural_operation(self.clone(), inputs);
        };

        let primal_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        let primals = context.primal().bind(self.clone(), Vec::new(), &primal_inputs)?;

        // The tangent accesses the same elements as the primal. Only the reference and the padding or stored value
        // change. Starts, masks, and reference transform bindings remain primal.
        let mut tangent_inputs = vec![reference.clone()];
        for (index, input) in inputs.iter().enumerate().skip(1) {
            let primal = context.primal_to_tangent(input.primal().clone())?;
            tangent_inputs.push(if index == value {
                Self::materialize_zero_from_residual_sources(context.tangent(), input.tangent().clone(), [&primal])?
            } else {
                primal
            });
        }

        let tangents = context.tangent().bind(self.clone(), Vec::new(), &tangent_inputs)?;
        check_count!("output", tangents, primals.len(), ProgramError);

        primals
            .into_iter()
            .zip(tangents)
            .map(|(primal, tangent)| DifferentiationDual::new(primal, MaybeZero::Value(tangent)))
            .collect()
    }
}

impl KernelCallOperation {
    /// Differentiates a call to this kernel that belongs to a program of another operation family. An operation family
    /// that can hold kernel calls uses this function in its [`DifferentiableOperation::jvp`] implementation.
    ///
    /// The rule replaces the call with calls to the kernels that [`VerifiedKernel::jvp`] or
    /// [`VerifiedKernel::pushforward`] derive from its body. A single call computes the outputs together with their
    /// tangents in an ordinary JVP. If the tangents are computed later (e.g., in a linearization), then the original
    /// call computes the outputs and a separate call computes the tangents. If no input or no output has a tangent,
    /// then the original call remains and its outputs have zero tangents.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation of the enclosing family that represents this call.
    ///   - `context`: Differentiation context of the instruction.
    ///   - `driver`: Differentiation driver that provides the kernel body as its only region.
    ///   - `inputs`: Primal inputs of the call with their tangents.
    ///   - `definition`: Function that recovers the [`KernelDefinition`] of a call from its body in the enclosing
    ///     family. The rule only calls it if it needs a derivative.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] if the kernel has no automatic derivative. It also returns the
    /// errors of `definition` and of the contexts that evaluate the calls.
    pub fn jvp_in_family<C, D, P, Extension, F>(
        &self,
        operation: C::Operation,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
        definition: F,
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError>
    where
        C: KernelCallContext<Extension>,
        C::Value: ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
        D: DifferentiationDriver<C>,
        P: DifferentiationPolicy<C>,
        Extension: KernelExtension,
        F: FnOnce(&Self, RegionRef<'_, C::Constant, C::Operation>) -> Result<KernelDefinition<Extension>, KernelError>,
    {
        self.validate_region_count(driver.region_count())?;

        // A structural zero needs no buffer. The body differentiates reads of an unselected input as constants.
        let primals = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        let (indices, tangents): (Vec<_>, Vec<_>) = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| Some((index, input.tangent().as_value()?.clone())))
            .unzip();

        // One fused launch computes the primal outputs and their tangents together. That call cannot be divided later,
        // so tangents that wait for their own inputs or for transposition need a launch of their own. Rematerialization
        // is why the contexts alone do not decide this, because it derives its body in one context before dividing it.
        let is_fused = context.rule() == DifferentiationRule::Jvp && std::ptr::eq(context.primal(), context.tangent());
        let live = self
            .parameter_output_types()
            .map(|r#type| Ok(!r#type.tangent()?.is_zero_space()))
            .collect::<Result<Vec<_>, DifferentiationError>>()?;
        if indices.is_empty() || !live.contains(&true) {
            let outputs = context.primal().bind(operation, driver.region_programs(), &primals)?;
            return outputs.into_iter().map(DifferentiationDual::new_with_zero_tangent).collect();
        }

        // Staging can defer verification to the consumer of the call, whose ordered assertion then keeps a failure
        // observable. A derivative accepts only effects on the kernel's own arrays, so the proof must exist here.
        let definition = definition(self, driver.region(0)?).map_err(ProgramError::custom)?;
        let verified = definition.verify().map_err(unsupported_derivative)?;

        // Some bodies only support separate launches (e.g., a tile load with a runtime bounds check). Any other error
        // does not depend on the number of launches.
        let jvp = match is_fused.then(|| verified.jvp(&indices)) {
            Some(Ok(jvp)) => Some(jvp),
            None
            | Some(Err(
                KernelTransformError::Unsupported { .. }
                | KernelTransformError::Kernel(
                    KernelError::UnsupportedOperation { .. }
                    | KernelError::Program(ProgramError::UnsupportedOperation { .. }),
                )
                | KernelTransformError::Differentiation(DifferentiationError::Program(
                    ProgramError::UnsupportedOperation { .. },
                )),
            )) => None,
            Some(Err(error)) => return Err(unsupported_derivative(error)),
        };

        let (outputs, tangents) = if let Some(jvp) = jvp {
            let mut outputs = context.primal().call_kernel(&jvp, &[primals, tangents].concat())?;
            check_count!("output", outputs, jvp.operation().parameter_output_types().count(), ProgramError);

            let tangents = outputs.split_off(live.len());
            (outputs, tangents)
        } else {
            // An eager context executes the primal call immediately, so report an unsupported derivative first.
            let pushforward = verified.pushforward(&indices).map_err(unsupported_derivative)?;
            pushforward.verify().map_err(unsupported_derivative)?;
            let outputs = context.primal().bind(operation, driver.region_programs(), &primals)?;

            // The pushforward recomputes the intermediate values that it needs, so only the primal inputs are saved.
            let mut arguments =
                primals.into_iter().map(|primal| context.primal_to_tangent(primal)).collect::<Result<Vec<_>, _>>()?;
            arguments.extend(tangents);
            let tangents = context.tangent().call_kernel(&pushforward, &arguments)?;

            // An eager primal output has the placement of its session, which the staged tangent call does not know.
            let tangents = outputs
                .iter()
                .zip(&live)
                .filter_map(|(output, live)| live.then_some(output))
                .zip(tangents)
                .map(|(output, tangent)| {
                    let target = output.r#type().tangent()?;
                    let tangent = tangent.into_projected()?;
                    Ok(C::Value::from_projected(tangent.align_tangent(<&ArrayType>::try_from(&target)?, &tangent)?))
                })
                .collect::<Result<Vec<_>, DifferentiationError>>()?;

            (outputs, tangents)
        };

        DifferentiationDual::from_live_tangents(outputs, tangents, &live)
    }
}

/// Checks that `indices` are distinct positions among the `count` inputs or outputs of a kernel call. The `role` names
/// the checked side in the error.
pub(crate) fn validate_selection(role: &str, indices: &[usize], count: usize) -> Result<(), KernelTransformError> {
    let mut selected = BTreeSet::new();
    match indices.iter().find(|&&index| index >= count || !selected.insert(index)) {
        None => Ok(()),
        Some(index) => Err(KernelTransformError::Unsupported {
            message: format!("invalid or repeated kernel differentiation {role} {index}"),
        }),
    }
}

/// Returns the members of `positions` whose arrays have tangents and cotangents (e.g., not those of integer arrays).
/// Each member is a position in `parameters`, which contains positions among the parameters of `call`.
pub(crate) fn differentiable_positions(
    positions: impl ExactSizeIterator<Item = usize>,
    call: &KernelCallOperation,
    parameters: &[usize],
) -> Result<Vec<usize>, DifferentiationError> {
    let mut differentiable = Vec::with_capacity(positions.len());
    for position in positions {
        if !call.parameters()[parameters[position]].r#type().tangent()?.is_zero_space() {
            differentiable.push(position);
        }
    }
    Ok(differentiable)
}

/// Returns the error for a kernel call that has no automatic derivative because of `error`.
pub(crate) fn unsupported_derivative<E: Into<KernelTransformError>>(error: E) -> DifferentiationError {
    let reason = match error.into() {
        KernelTransformError::Unsupported { message } => message,
        error => error.to_string(),
    };

    ProgramError::UnsupportedOperation {
        message: format!("{reason} (use an explicit kernel derivative or a pure fallback instead)"),
    }
    .into()
}

/// Differentiates `program` with one loop over both primal and tangent state for each original loop.
fn fused_jvp<O>(
    program: &ValueProgram<O>,
    differentiate: impl FnOnce(&ValueProgram<O>) -> Result<ValueProgram<O>, DifferentiationError>,
) -> Result<ValueProgram<O>, DifferentiationError>
where
    O: Operation<Type = ArrayIrType> + OperationPayloadProjection + From<WhileOperation<ArrayIrType>>,
{
    // The fused rule runs the original condition on primal state alone. A write there would leave the tangent
    // reference unchanged, even on the last evaluation of the condition.
    let mut has_loops = false;
    for (_, instruction) in program.entry_region_ref().instructions_in_closure() {
        if instruction.operation().projected_payload::<WhileOperation<ArrayIrType>>().is_some() {
            has_loops = true;
            let condition = program.region_ref(instruction.regions()[0])?;
            let writes =
                condition.instructions_in_closure().any(|(_, instruction)| {
                    instruction.operation().effects().reference_effects().iter().any(|effect| {
                        !matches!(effect, ReferenceEffect::Access { mode: ReferenceAccessMode::Read, .. })
                    })
                });
            if writes {
                return Err(ProgramError::UnsupportedOperation {
                    message: "kernel differentiation does not support writes in a loop condition".to_owned(),
                }
                .into());
            }
        }
    }

    if !has_loops {
        return differentiate(program);
    }

    // The forward rule of a bounded loop computes the tangents in a separate scan that supports reverse mode but has
    // no kernel lowering. The rule of an unbounded loop adds them to the state of one loop with the same number of
    // iterations. Apply that rule and restore the original operation afterwards. The rule copies the pipelining hint
    // to its loop, so the hint can hold the position of the original in the meantime.
    let mut loops = Vec::new();
    let program = program.map_operations(|operation| {
        let Some(operation) = operation.projected_payload::<WhileOperation<ArrayIrType>>() else {
            return Ok(operation.clone());
        };
        loops.push(*operation);
        let position = NonZeroUsize::new(loops.len()).unwrap();
        Ok(operation.with_iteration_bound(None)?.with_pipeline_stages(position).into())
    })?;

    Ok(differentiate(&program)?.map_operations(|operation| {
        let Some(operation) = operation.projected_payload::<WhileOperation<ArrayIrType>>() else {
            return Ok(operation.clone());
        };
        let position = operation.pipeline_stages().unwrap().get();
        Ok(loops[position - 1].into())
    })?)
}

/// Gives a store guarded by its own window mask the corresponding mask on its tangent reference. Both windows select
/// exactly the same elements, but initialization must see that each store covers its own valid elements. Other
/// consumers of the original mask, including stores guarded by a different window, retain it unchanged.
fn tangent_window_masks(
    body: &ValueProgram<KernelOperation>,
    tangents: &[usize],
) -> Result<ValueProgram<KernelOperation>, ProgramError> {
    let entry = body.entry_region_ref();
    if !entry
        .instructions_in_closure()
        .any(|(_, instruction)| matches!(instruction.operation(), KernelOperation::MaskedStore(_)))
    {
        return Ok(body.clone());
    }

    let primal_count = entry.input_ids().len() - tangents.len();
    let references = entry.input_ids().iter().map(|&atom| ValueId::new(entry.id(), atom)).collect::<Vec<_>>();
    let primals = references[primal_count..].iter().copied().zip(tangents.iter().map(|&i| references[i])).collect();
    rewrite_tangent_window_masks(entry, &primals, BTreeMap::new(), &mut BTreeMap::new())
}

/// Resolves references, masks and transform inputs separately at each attachment of a shared region.
fn rewrite_tangent_window_masks(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
    primals: &BTreeMap<ValueId, ValueId>,
    mut bindings: BTreeMap<ValueId, ValueId>,
    forwarded_inputs: &mut BTreeMap<ValueId, Option<usize>>,
) -> Result<ValueProgram<KernelOperation>, ProgramError> {
    // A store can use a reference returned by an earlier loop or condition.
    for &output in region.instructions().iter().flat_map(|instruction| instruction.outputs()) {
        if region.atoms()[output.index()].r#type().is_reference()
            && let Some(index) = region.forwarded_input_index(output, forwarded_inputs)?
        {
            let input = ValueId::new(region.id(), region.input_ids()[index]);
            bindings.insert(ValueId::new(region.id(), output), bindings.get(&input).copied().unwrap_or(input));
        }
    }

    let origin = |id, atom| {
        let value = ValueId::new(id, atom);
        bindings.get(&value).copied().unwrap_or(value)
    };

    rewrite_region(region, region.input_types(), &mut |builder, id, instruction, inputs| {
        if !instruction.regions().is_empty() {
            let (state, body) = match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Condition(_)) => (&instruction.inputs()[1..], None),
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    (instruction.inputs(), Some(region.with_id(instruction.regions()[1])?))
                }
                _ => return Ok(None),
            };

            let mut attached = Vec::new();
            for &child in instruction.regions() {
                let nested = region.with_id(child)?;
                let mut values = bindings.clone();
                for (index, &atom) in state.iter().enumerate() {
                    // A changing carry need not match its initial mask or view after the first iteration.
                    if let Some(body) = body
                        && !body.preserves_loop_input(index, forwarded_inputs)?
                    {
                        continue;
                    }
                    values.insert(ValueId::new(child, nested.input_ids()[index]), origin(id, atom));
                }

                let rewritten = rewrite_tangent_window_masks(nested, primals, values, forwarded_inputs)?;
                attached.push(builder.import_program(rewritten));
            }

            let operation = instruction.operation().clone();
            let provenance = Some(instruction.provenance().clone());
            return Ok(Some(builder.add_instruction(operation, attached, inputs.to_vec(), provenance)?.to_vec()));
        }

        let KernelOperation::MaskedStore(store) = instruction.operation() else { return Ok(None) };
        let Some(&primal) = primals.get(&origin(id, instruction.inputs()[0])) else { return Ok(None) };
        let mask = origin(id, instruction.inputs()[2]);
        let producers = region.with_id(mask.region())?.instructions();
        if let Some(producer) = producers.iter().find(|producer| producer.outputs().contains(&mask.atom()))
            && let KernelOperation::WindowMask(window) = producer.operation()
            && origin(mask.region(), producer.inputs()[0]) == primal
            && window.transforms() == store.transforms()
            && producer.inputs()[1..]
                .iter()
                .map(|&atom| origin(mask.region(), atom))
                .eq(instruction.inputs()[3..].iter().map(|&atom| origin(id, atom)))
        {
            let mut inputs = inputs.to_vec();
            inputs[2] = stage(builder, producer, window.clone(), [&inputs[..1], &inputs[3..]].concat())?;
            builder.add_instruction(store.clone(), vec![], inputs, Some(instruction.provenance().clone()))?;
            return Ok(Some(vec![]));
        }

        Ok(None)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayElement, ArrayOperation, Assert, AssertionError, Broadcast, Compare, ComparisonDirection,
        ConvertElementType, Cumulative, DataType, DimensionValue, Dot, DotDimensionNumbers, EagerContext, Exp,
        FillLike, FlatProgram, Layout, Memory, Mul, MulOperation, Pad, Placeholder, Reduce, ReductionKind,
        ReferenceRead, ReferenceReadOperation, ReferenceWrite, ReferenceWriteOperation, Reshape, Slice, TiledLayout,
        Tracer, TracingContext, Transpose, Value, bf16, composite, differentiate_at, f16,
    };
    use ryft_macros::kernel;

    use crate::authoring::{KernelContextExtension, MappingExpression, ParameterWindow};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelParameter};
    use crate::grids::GridExecution::{Parallel, Sequential};
    use crate::grids::{Grid, GridAxis};
    use crate::indexing::TileLoadOperation;
    use crate::memory::MaskedLoadOperation;
    use crate::operations::tests::TestExtension;
    use crate::transforms::tests::{
        TestBuilder, TestEagerContext, TestValue, asserting_vector_definition, copy_call, copy_definition,
        scalar_copy_definition,
    };

    use super::*;

    /// Traces programs that call kernels on the host.
    type TestContext = TracingContext<TestValue, KernelOperation>;

    /// Value of a program that calls kernels on the host.
    type TestTracer = Tracer<TestContext>;

    /// Returns the cumulative product and the cumulative maximum of each row of `values`.
    fn cumulative_rows<V: Cumulative>(values: &V) -> Result<(V, V), ProgramError> {
        Ok((values.cumulative_product(1)?, values.cumulative_max(1)?))
    }

    /// Returns a kernel that computes a matrix product in tiles of two by two elements and accumulates the products of
    /// these tiles along the sequential axis `k`.
    fn tiled_product_definition(left: &Array, right: &Array) -> KernelDefinition {
        #[kernel(
            crate = "crate",
            grid(
                i = left.shape()[0].div_ceil(2),
                j = right.shape()[1].div_ceil(2),
                k = sequential(left.shape()[1].div_ceil(2)),
            )
        )]
        fn tiled_product(
            #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] left: &Array,
            #[input(data_type = F32, rank = 2, block = [2, 2], index = [k, j], boundary = masked)] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], right.shape()[1]],
                block = [2, 2],
                index = [i, j],
                boundary = masked,
            )]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([2, 2]));
            }
            output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
        }

        tiled_product::definition(&left.r#type(), &right.r#type()).unwrap()
    }

    /// Returns a matrix of small integers that differ along both axes.
    pub(crate) fn integer_matrix(shape: [usize; 2], seed: usize) -> Array {
        let values = (0..shape[0] * shape[1]).map(|index| ((index * 7 + seed) % 11) as f32 - 5.).collect::<Vec<_>>();
        Array::vector(values).unwrap().reshape(shape).unwrap()
    }

    /// Returns the product of two matrices.
    fn matrix_product(left: &Array, right: &Array) -> Array {
        left.dot(right, &DotDimensionNumbers::matmul()).unwrap()
    }

    /// The conditional form skips tile three. The other form first finds the maximum score, including the zero score
    /// of an extra key with value zero that keeps the denominator positive for an empty table.
    fn attention_definition<const CONDITIONAL: usize>() -> KernelDefinition {
        #[kernel(crate = "crate")]
        fn attention<const SKIP: usize>(
            #[input(data_type = F32, rank = 0)] query: &Array,
            #[input(data_type = F32, rank = 1)] keys: &Array,
            #[input(data_type = F32, rank = 1)] values: &Array,
            #[input(data_type = U32, rank = 1)] visits: &Array,
            #[input(data_type = U32, rank = 0)] count: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let q = query.load();
            let key_tiles = keys.tiles([2]).pad(1.5);
            let value_tiles = values.tiles([2]).pad(-0.5);
            let indices = visits.tiles([1]).pad(0);
            let limit = count.load();
            let mut shift = 0.0f32;
            let mut denominator = 1.0f32;
            #[specialize]
            if SKIP == 0 {
                let mut position = 0u32;
                let mut maximum = 0.0f32;
                #[bound(4)]
                while position < limit {
                    let tile = indices.load([position]).reshape([]);
                    maximum = maximum.maximum((q * key_tiles.load([tile])).max([0]));
                    position += 1u32;
                }
                shift = maximum.stop_gradient();
                denominator = (0.0f32 - shift).exp();
            }

            let mut step = 0u32;
            let mut numerator = 0.0f32;
            #[bound(4)]
            #[pipeline(stages = 2)]
            while step < limit {
                let tile = indices.load([step]).reshape([]);
                #[specialize]
                if SKIP == 1 {
                    if tile != 3u32 {
                        let weights = (q * key_tiles.load([tile])).exp();
                        numerator = numerator + (weights * value_tiles.load([tile])).sum([0]);
                        denominator = denominator + weights.sum([0]);
                    }
                } else {
                    let weights = (q * key_tiles.load([tile]) - shift).exp();
                    numerator = numerator + (weights * value_tiles.load([tile])).sum([0]);
                    denominator = denominator + weights.sum([0]);
                }
                step += 1u32;
            }
            output.store(numerator / denominator);
        }

        let types = attention_inputs(0, 0.).into_iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        attention::definition::<CONDITIONAL>(&types[0], &types[1], &types[2], &types[3], &types[4]).unwrap()
    }

    /// Moves the query and keys along the direction used for central differences.
    fn attention_inputs(count: u32, step: f32) -> Vec<Array> {
        vec![
            Array::scalar(0.5 + step).unwrap(),
            Array::vector(vec![0.25 - step, 0.5, 1.0 + step]).unwrap(),
            Array::vector(vec![1f32, 3., 2.]).unwrap(),
            Array::vector(vec![1u32, 3, 2, 0]).unwrap(),
            Array::scalar(count).unwrap(),
        ]
    }

    /// Adds weighted contributions from a scalar and tiles loaded before and inside the loop.
    fn weighted_loop_definition<T: ArrayElement>() -> KernelDefinition {
        #[kernel(crate = "crate")]
        fn weighted<Element: ArrayElement>(
            #[input(data_type = Element, rank = 0)] x: &Array,
            #[input(data_type = Element, rank = 1)] samples: &Array,
            #[input(data_type = U32, rank = 0)] index: &Array,
            #[input(data_type = F32, rank = 0)] outside: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let negated = -x.load();
            let tiles = samples.tiles([1]).pad(0);
            let first = tiles.load([0]).reshape([]) as f32;
            let second = tiles.load([1]).reshape([]) as f32;
            let position = index.load();
            let next = tiles.load([position + 1u32]).reshape([]);
            let mut total = 0.0f32;
            let mut weight = 1.0f32;
            for step in 0..514 {
                let sample = tiles.load([position]).reshape([]) as f32;
                total += (sample + (next as f32) - (negated as f32)) * weight;
                weight = 0.00048828125f32;
            }
            let correction = (first + second + (x.load() as f32)) * outside.load();
            output.store(total + correction - (tiles.load([0]).reshape([]) as f32) * 2.0);
        }

        weighted::definition::<T>(
            &ArrayType::scalar(T::data_type()),
            &ArrayType::new_static(T::data_type(), [2]),
            &ArrayType::scalar(DataType::U32),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap()
    }

    #[test]
    fn test_verified_kernel_jvp() {
        #[kernel(crate = "crate")]
        fn product(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
        ) {
            output.store(x.load() * y.load());
            saved.store(index.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = product::definition(&scalar, &ArrayType::scalar(DataType::I32), &scalar).unwrap();
        let batched = definition.batched(2, &[Some(0); 5], 2).unwrap();
        let verified = batched.verify().unwrap();
        let x = Array::vector(vec![2f32, 4.]).unwrap();
        let index = Array::vector(vec![1i32, 2]).unwrap();
        let y = Array::vector(vec![3f32, 5.]).unwrap();
        let product = Array::vector(vec![6f32, 20.]).unwrap();

        // Reverse the tangent inputs. Neither the integer input nor its copy occupies a tangent slot.
        let jvp = verified.jvp(&[2, 1, 0]).unwrap();
        assert_eq!(jvp.operation().grid(), batched.operation().grid());
        for (tangent, primal) in jvp.operation().parameters()[5..].iter().zip([4, 0, 1]) {
            assert_eq!(tangent.mapping(), batched.operation().parameters()[primal].mapping());
        }
        let dx = Array::vector(vec![7f32, 3.]).unwrap();
        let dy = Array::vector(vec![2f32, 6.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), index.clone(), y.clone(), dy, dx], 2),
            Ok(vec![product.clone(), index.clone(), Array::vector(vec![25f32, 39.]).unwrap()]),
        );

        // An inactive floating-point output still needs a fully initialized tangent buffer.
        let jvp = verified.jvp(&[]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x, index.clone(), y], 2),
            Ok(vec![product, index, Array::vector(vec![0f32, 0.]).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_jvp_tiles() {
        #[kernel(crate = "crate")]
        fn square(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]], tile = [2], boundary = masked)] squares: &mut Array,
        ) {
            let [i] = squares.tile_index();
            let tiles = input.tiles([2]).pad(0.0);
            let tile = tiles.load([i]);
            squares.store(tile * tile);
        }

        let definition = square::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        let x = Array::vector(vec![2f32, -3., 4.]).unwrap();
        let dx = Array::vector(vec![1f32, 2., 3.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), dx.clone()], 2),
            Ok(vec![Array::vector(vec![4f32, 9., 16.]).unwrap(), Array::vector(vec![4f32, -12., 24.]).unwrap()]),
        );

        // The direction is fixed. Differentiating the first tangent with respect to the primal gives 2 dx.
        let second = jvp.verify().unwrap().jvp(&[0]).unwrap();
        let outputs = second.interpret(vec![x, dx, Array::vector(vec![1f32; 3]).unwrap()], 2).unwrap();
        assert_eq!(outputs[3], Array::vector(vec![2f32, 4., 6.]).unwrap());
    }

    #[test]
    fn test_verified_kernel_jvp_window_masks() {
        let parameter = |size, access, boundary| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![2],
                boundary,
                indices: vec![MappingExpression::GridCoordinate(0)],
            };
            (ArrayType::new_static(DataType::F32, [size]), access, window)
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![
                parameter(3, KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
                parameter(4, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
                parameter(3, KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let padded = context.masked_load_or(&references[0], -1f32)?;
            references[1].write(&padded)?;
            let valid = context.window_mask(&references[2])?;
            let state = vec![references[2].clone(), padded, valid];
            context.for_loop(0..2, None, state, |index, state| {
                index.context().masked_store(&state[0], &state[1], &state[2])?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();

        // The first output exposes the padding and its zero tangent. Each store to the second output
        // initializes exactly its own valid elements, which the verifier checks on both references.
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        jvp.verify().unwrap();
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();
        let dx = Array::vector(vec![4f32, 5., 6.]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x.clone(), dx.clone()], 2),
            Ok(vec![
                Array::vector(vec![1f32, 2., 3., -1.]).unwrap(),
                x,
                Array::vector(vec![4f32, 5., 6., 0.]).unwrap(),
                dx
            ]),
        );
    }

    #[test]
    fn test_verified_kernel_jvp_dimension_comparison() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2)]).unwrap(),
            vec![
                (vector.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (vector, KernelParameterAccess::WriteOnly, window),
                (ArrayType::scalar(DataType::Boolean), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let tile = context.tile_load(&references[0], [2], &coordinates[..1], Some(0f32))?;
            references[1].write(&tile)?;
            references[2].write(&context.compare_dimension(&coordinates[0], ComparisonDirection::NotEqual, 0)?)
        })
        .unwrap();

        // The comparison belongs to the primal body, and its Boolean output has no tangent slot. The flag holds the
        // value from the last step.
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        let x = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
        let dx = Array::vector(vec![5f32, 6., 7., 8.]).unwrap();
        assert_eq!(jvp.interpret(vec![x.clone(), dx.clone()], 2), Ok(vec![x, Array::scalar(true).unwrap(), dx]));
    }

    #[test]
    fn test_verified_kernel_jvp_control_flow() {
        #[kernel(crate = "crate")]
        fn rectified_square(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let mut total = base;
            if base > 0.0 {
                total = total * base;
            }
            output.store(total);
        }

        // Each branch of a body entirely in array IR computes its own tangent.
        let definition = rectified_square::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
        for (x, y, dy) in [(2f32, 4f32, 20f32), (-3.0, -3.0, 5.0)] {
            assert_eq!(
                jvp.interpret(vec![Array::scalar(x).unwrap(), Array::scalar(5f32).unwrap()], 1),
                Ok(vec![Array::scalar(y).unwrap(), Array::scalar(dy).unwrap()]),
            );
        }
    }

    #[test]
    fn test_verified_kernel_jvp_loops() {
        #[kernel(crate = "crate")]
        fn looped(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let mut total = base;
            for outer in 0..2 {
                for inner in 0..3 {
                    total = total * base;
                }
                total = total + base;
                output.store(total);
            }
        }

        #[kernel(crate = "crate")]
        fn written_out(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let first = base * base * base * base + base;
            output.store(first * base * base * base + base);
        }

        // The loops carry the tangent of the product and the tangent reference of the output.
        let scalar = ArrayType::scalar(DataType::F32);
        let inputs = vec![Array::scalar(2f32).unwrap(), Array::scalar(5f32).unwrap()];
        let expected = Ok(vec![Array::scalar(146f32).unwrap(), Array::scalar(2405f32).unwrap()]);
        for definition in [looped::definition(&scalar).unwrap(), written_out::definition(&scalar).unwrap()] {
            let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
            jvp.verify().unwrap();
            assert_eq!(jvp.interpret(inputs.clone(), 1), expected);
        }

        // Only the bound stops this loop, which computes the fourth power. The derivative keeps the bound and the hint.
        let input = KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let mut body = TestBuilder::new();
        let references = call.parameters().iter().map(|parameter| body.add_input(parameter.body_type()));
        let references = references.collect::<Vec<_>>();
        let base = body.add_instruction(ReferenceReadOperation::new(), vec![], vec![references[0]], None).unwrap()[0];
        let r#type = body.atoms()[base.index()].r#type().into_owned();

        let mut condition = TestBuilder::new();
        let state = [condition.add_input(r#type.clone()), condition.add_input(r#type.clone())];
        let predicate = condition.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let condition: FlatProgram<TestEagerContext> =
            condition.build(vec![predicate], vec![Placeholder; state.len()], vec![Placeholder]).unwrap();

        let mut step = TestBuilder::new();
        let state = [step.add_input(r#type.clone()), step.add_input(r#type)];
        let multiply = ArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new()));
        let product = step.add_instruction(multiply, vec![], state.to_vec(), None).unwrap()[0];
        let step: FlatProgram<TestEagerContext> =
            step.build(vec![state[0], product], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();

        let operation = WhileOperation::<ArrayIrType>::new()
            .with_iteration_bound(3)
            .unwrap()
            .with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let regions = vec![body.import_program(condition), body.import_program(step)];
        let result = body.add_instruction(operation, regions, vec![base; 2], None).unwrap()[1];
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![references[1], result], None)
            .unwrap();
        let body = body.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();

        let loops = jvp.body().instructions().iter().filter_map(|instruction| {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                return None;
            };
            Some(*operation)
        });
        assert_eq!(loops.collect::<Vec<_>>(), vec![operation]);
        assert_eq!(jvp.interpret(inputs, 1), Ok(vec![Array::scalar(16f32).unwrap(), Array::scalar(160f32).unwrap()]));
    }

    #[test]
    fn test_verified_kernel_jvp_loop_with_tile_loads() {
        let definition = attention_definition::<1>();
        let jvp = definition.verify().unwrap().jvp(&[1, 0]).unwrap();
        jvp.verify().unwrap();
        let mut loops = jvp
            .body()
            .instructions()
            .iter()
            .filter_map(|instruction| instruction.operation().projected_payload::<WhileOperation<ArrayIrType>>());
        let operation = loops.next().unwrap();
        assert_eq!(operation.iteration_bound(), Some(4));
        assert_eq!(operation.pipeline_stages(), NonZeroUsize::new(2));
        assert_eq!(loops.next(), None);

        let scalar = |value: &Array| value.elements::<f32>().unwrap()[0];
        for count in [0, 1, 3, 7] {
            let mut arguments = attention_inputs(count, 0.);
            arguments.extend([Array::vector(vec![-1f32, 0., 1.]).unwrap(), Array::scalar(1f32).unwrap()]);
            let outputs = jvp.interpret(arguments, 1).unwrap();
            let evaluate = |step| scalar(&definition.interpret(attention_inputs(count, step), 1).unwrap()[0]);
            assert_eq!(scalar(&outputs[0]), evaluate(0.));
            let expected = (evaluate(0.001) - evaluate(-0.001)) / 0.002;
            let actual = scalar(&outputs[1]);
            assert!((actual - expected).abs() < 0.0002, "count {count}, expected {expected}, got {actual}");
        }
    }

    #[test]
    fn test_verified_kernel_jvp_invalid() {
        let copy = scalar_copy_definition();
        for (selection, index) in [(&[0, 0][..], 0), (&[1], 1)] {
            assert_eq!(
                copy.verify().unwrap().jvp(selection).unwrap_err(),
                KernelTransformError::Unsupported {
                    message: format!("invalid or repeated kernel differentiation input {index}"),
                },
            );
        }

        assert_eq!(
            copy_definition().verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation does not support read-write parameters".to_owned(),
            },
        );
        let assertion = asserting_vector_definition(KernelParameterAccess::ReadOnly);
        assert_eq!(
            assertion.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation requires effects confined to the kernel's arrays".to_owned(),
            },
        );

        // A target operation has no forward rule, even when it only accesses the kernel's arrays.
        let operation = TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] };
        let extension = KernelDefinition::trace(copy_call(ArrayType::scalar(DataType::I32)), |(references, _)| {
            references[0].context().bind(KernelOperation::Extension(operation), vec![], &references)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            extension.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "kernel differentiation does not support `test_copy_into`".to_owned(),
            })),
        );

        // Even a loop that takes no steps runs its condition once. Its write would skip the tangent reference.
        let written: KernelDefinition =
            KernelDefinition::trace(copy_call(ArrayType::scalar(DataType::F32)), |(references, _)| {
                let context = references[0].context().clone();
                context.while_loop(
                    1,
                    None,
                    references,
                    |condition, state| {
                        state[1].write(&state[0].read()?)?;
                        condition.full([], false)
                    },
                    |_, state| Ok(state),
                )?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            written.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "kernel differentiation does not support writes in a loop condition".to_owned(),
            })),
        );

        // The padding comes from the second input, which has a tangent, while the masked reference has none.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let input = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input, output]).unwrap();
        let padded: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = context.window_mask(&references[0])?;
            let inputs = [references[0].clone(), mask, references[1].read()?];
            let loaded = context.bind(MaskedLoadOperation::new(), vec![], &inputs)?;
            references[2].write(&loaded[0])
        })
        .unwrap();
        let verified = padded.verify().unwrap();
        assert_eq!(
            verified.jvp(&[1]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "`masked_load` requires a tangent reference for a live value tangent".to_owned(),
            })),
        );
        verified.jvp(&[0, 1]).unwrap();
    }

    #[test]
    fn test_verified_kernel_pushforward() {
        #[kernel(crate = "crate")]
        fn scaled(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            saved.store(index.load());
            output.store(x.load() * y.load() + y.load());
        }

        // The integer input and its copy have no tangents, and the tangents come in selection order. The body does not
        // load the integer, but the call still takes it.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = scaled::definition(&scalar, &ArrayType::scalar(DataType::I32), &scalar).unwrap();
        let pushforward = definition.verify().unwrap().pushforward(&[2, 1, 0]).unwrap();
        pushforward.verify().unwrap();
        assert_eq!(
            pushforward.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[]>, %1:ref<i32[]>, %2:ref<f32[]>, %3:ref<f32[]>, %4:ref<f32[]>, %5:ref<f32[]> .
                let %6:f32[] = reference_read %0
                    %7:f32[] = reference_read %4
                    %8:f32[] = reference_read %2
                    %9:f32[] = reference_read %3
                    %10:f32[] = mul %8 %7
                    %11:f32[] = mul %6 %9
                    %12:f32[] = add %10 %11
                    %13:f32[] = reference_read %3
                    %14:f32[] = add %12 %13
                    () = reference_write %5 %14
                in ()"},
        );
        let [x, y, dy, dx] = [2f32, 3., 5., 7.].map(|value| Array::scalar(value).unwrap());
        assert_eq!(
            pushforward.interpret(vec![x, Array::scalar(4i32).unwrap(), y, dy, dx], 1),
            Ok(vec![Array::scalar(36f32).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_pushforward_control_flow() {
        #[kernel(crate = "crate")]
        fn gated(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[input(data_type = F32, rank = 0)] z: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
            #[output(data_type = I32, shape = [])] count: &mut Array,
        ) {
            let mut limit = z.load();
            for step in 0..2 {
                limit = limit * z.load();
            }
            if limit > 0.0 {
                count.store(1i32);
            } else {
                count.store(0i32);
            }

            let base = x.load();
            let mut total = base;
            if base > 0.0 {
                total = total * y.load();
            }
            output.store(total);
        }

        // Only the integer output needs the loop and only the primal output needs `y`, so the tangent loads neither
        // `y` nor `z`.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = gated::definition(&scalar, &scalar, &scalar).unwrap();
        let pushforward = definition.verify().unwrap().pushforward(&[1]).unwrap();
        pushforward.verify().unwrap();
        assert_eq!(
            pushforward.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[]>, %1:ref<f32[]>, %2:ref<f32[]>, %3:ref<f32[]>, %4:ref<f32[]> .
                let %5:f32[] = reference_read %0
                    %6:f32[] = const 0.0
                    %7:bool[] = compare [direction=GreaterThan] %5 %6
                    %8:f32[] = condition %7 %5 %3 [
                        true={
                            lambda %0:f32[], %1:ref<f32[]> .
                            let %2:f32[] = reference_read %1
                                %3:f32[] = mul %0 %2
                            in (%3)
                        },
                        false={
                            lambda %0:f32[], %1:ref<f32[]> .
                            let %2:f32[] = zero [type=f32[]]
                            in (%2)
                        },
                    ]
                    () = reference_write %4 %8
                in ()"},
        );

        for (x, expected) in [(3f32, 21f32), (-3., 0.)] {
            let inputs = [x, 2., 5., 7.].map(|value| Array::scalar(value).unwrap());
            assert_eq!(pushforward.interpret(inputs.to_vec(), 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }
    }

    #[test]
    fn test_verified_kernel_pushforward_loop_with_tile_loads() {
        let definition = attention_definition::<0>();
        let verified = definition.verify().unwrap();
        let tangents = [
            Array::scalar(1f32).unwrap(),
            Array::vector(vec![-1f32, 0., 1.]).unwrap(),
            Array::vector(vec![2f32, 3., -4.]).unwrap(),
        ];
        for selected in [&[0][..], &[1], &[2], &[2, 0, 1]] {
            let jvp = verified.jvp(selected).unwrap();
            let pushforward = verified.pushforward(selected).unwrap();
            pushforward.verify().unwrap();
            for count in [0, 1, 3, 7] {
                let mut inputs = attention_inputs(count, 0.);
                inputs.extend(selected.iter().map(|&input| tangents[input].clone()));
                let outputs = jvp.interpret(inputs.clone(), 1).unwrap();
                assert_eq!(pushforward.interpret(inputs, 1), Ok(outputs[1..].to_vec()));
            }
        }

        let conditional = attention_definition::<1>();
        let verified = conditional.verify().unwrap();
        assert_eq!(
            verified.pushforward(&[1]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "a kernel cannot be differentiated with respect to input 1 because a condition or a nested \
                          loop loads one of its tiles, so move the load into the outer loop body"
                    .to_owned(),
            },
        );
        assert_eq!(
            verified.pushforward(&[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "a condition or a nested loop loads a tile of input 1, so move the load into the outer \
                          loop body"
                    .to_owned(),
            })),
        );

        // The second tile is outside the view even though it would fit in the underlying array.
        #[kernel(crate = "crate")]
        fn sliced(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [2])] y: &mut Array,
        ) {
            let half = x.slice([0..2]);
            let tiles = half.tiles([2]).pad(0.0);
            let mut value = zeros::<f32>([2]);
            for step in 0..2 {
                value += tiles.load([1]);
            }
            y.store(value);
        }

        let input = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
        let definition = sliced::definition(&input.r#type()).unwrap();
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::vector(vec![0f32, 0.]).unwrap()]));
        assert_eq!(
            definition.verify().unwrap().pushforward(&[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "cannot represent loop tiles of input 0 as slices because the body loads tiles from a part \
                          of a window, so load from the whole array"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pushforward_loop_with_large_start() {
        // The tile helper clamps an out-of-range index before scaling it. Bind the element start directly so that
        // narrowing it to U32 would wrap to zero. Multiplying by the first tile makes both the padding and its
        // zero tangent observable.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let scalar = ArrayType::scalar(DataType::F32);
        let source = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let padding = KernelParameter::whole_array(scalar, KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![source, padding, output]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let initial = vec![references[0].clone(), references[1].read()?, context.full([2], 0f32)?];
            let result = context.for_loop(0..2, None, initial, |index, state| {
                let context = index.context();
                let tile = |start| -> Result<_, ProgramError> {
                    let start = context.lift(TestValue::Dimension(DimensionValue::constant(start)?))?;
                    let inputs = [state[0].clone(), start, state[1].clone()];
                    let types = inputs.each_ref().map(|input| input.r#type().into_owned());
                    let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked)?.with_input_types(&types)?;
                    Ok(context.bind(KernelOperation::TileLoad(load), vec![], &inputs)?.remove(0))
                };
                let start = usize::try_from(1u64 << 32).unwrap_or(1 << 16);
                Ok(vec![state[0].clone(), state[1].clone(), tile(0)?.mul(&tile(start)?)?])
            })?;
            references[2].write(&result[2])
        })
        .unwrap();

        let verified = definition.verify().unwrap();
        let inputs = vec![
            Array::vector(vec![1f32, 2.]).unwrap(),
            Array::scalar(1.5f32).unwrap(),
            Array::vector(vec![3f32, 4.]).unwrap(),
        ];
        let tangent = Array::vector(vec![4.5f32, 6.]).unwrap();
        assert_eq!(
            verified.jvp(&[0]).unwrap().interpret(inputs.clone(), 1),
            Ok(vec![Array::vector(vec![1.5f32, 3.]).unwrap(), tangent.clone()]),
        );
        let pushforward = verified.pushforward(&[0]).unwrap();
        pushforward.verify().unwrap();
        assert_eq!(pushforward.interpret(inputs, 1), Ok(vec![tangent]));
        assert_eq!(
            verified.pushforward(&[0, 1]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "cannot represent loop tiles of input 0 as slices because the padding may change or have \
                          a tangent, so use constant padding"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pushforward_loop_with_batched_tiles() {
        // Only the keys and their tangents have a batch axis. Both items follow the same table and loop count.
        let definition = attention_definition::<0>();
        let axes = [None, Some(0), None, None, None, Some(0), Some(0)];
        let batched = definition.batched(2, &axes[..6], 2).unwrap();
        let pushforward = batched.verify().unwrap().pushforward(&[1]).unwrap();
        let separate = definition.verify().unwrap().pushforward(&[1]).unwrap();
        let batched_pushforward = separate.batched(2, &axes, 2).unwrap();

        let mut inputs = attention_inputs(4, 0.);
        inputs[1] = integer_matrix([2, 3], 1);
        inputs.push(integer_matrix([2, 3], 5));
        let expected = batched_pushforward.interpret(inputs.clone(), 2).unwrap();
        assert_eq!(pushforward.interpret(inputs, 2), Ok(expected));
    }

    #[test]
    fn test_verified_kernel_pushforward_loop_with_grid_and_batched_tiles() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn looped(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]);
            let mut value = tiles.load([i]);
            for step in 0..2 {
                value = value + tiles.load([1]);
            }
            y.store(value);
        }

        // Each batch item reads its own tile at the grid point and twice adds its own second tile.
        let definition = looped::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 4).unwrap();
        let pushforward = batched.verify().unwrap().pushforward(&[0]).unwrap();
        pushforward.verify().unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [2, 4]);
        let tangent = Array::from_elements(matrix.clone(), &[1f32, 2., 3., 4., 5., 6., 7., 8.]).unwrap();
        let expected = Array::from_elements(matrix, &[7f32, 10., 9., 12., 19., 22., 21., 24.]).unwrap();
        assert_eq!(pushforward.interpret(vec![integer_matrix([2, 4], 2), tangent], 4), Ok(vec![expected]));
    }

    #[test]
    fn test_verified_kernel_pushforward_carry_axis() {
        // The last tiles along all three axes are partial.
        let [left, right] = [integer_matrix([3, 5], 1), integer_matrix([5, 3], 3)];
        let [left_tangent, right_tangent] = [integer_matrix([3, 5], 5), integer_matrix([5, 3], 0)];
        let definition = tiled_product_definition(&left, &right);
        let pushforward = definition.verify().unwrap().pushforward(&[0]).unwrap();
        let signature = "lambda %0:ref<f32[2, 2]>, %1:ref<f32[2, 2]>, %2:ref<f32[2, 2]>, %3:ref<f32[2, 2]>, \
                         %4:dimension<program_0 ∈ [0, 2)>, %5:dimension<program_1 ∈ [0, 2)>, \
                         %6:dimension<program_2 ∈ [0, 3)> .";
        assert_eq!(
            pushforward.body().to_string(),
            formatdoc! {"
                {signature}
                let %7:bool[] = constant [value=true]
                    %8:bool[2, 2] = broadcast [output_type=bool[2, 2], output_axes=[]] %7
                    %9:f32[2, 2] = zero [type=f32[2, 2]]
                    %10:f32[2, 2] = masked_load %1 %8 %9
                    %11:bool[] = constant [value=true]
                    %12:bool[2, 2] = broadcast [output_type=bool[2, 2], output_axes=[]] %11
                    %13:f32[2, 2] = zero [type=f32[2, 2]]
                    %14:f32[2, 2] = masked_load %2 %12 %13
                    %15:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %14 %10
                    %16:dimension<0> = const 0
                    %17:bool[] = compare [direction=Equal] %6 %16
                    () = condition %17 %3 [
                        true={{
                            lambda %0:ref<f32[2, 2]> .
                            let %1:f32[2, 2] = zero [type=f32[2, 2]]
                                () = reference_write %0 %1
                            in ()
                        }},
                        false={{
                            lambda %0:ref<f32[2, 2]> .
                            in ()
                        }},
                    ]
                    %18:bool[] = constant [value=true]
                    %19:bool[2, 2] = broadcast [output_type=bool[2, 2], output_axes=[]] %18
                    %20:f32[2, 2] = zero [type=f32[2, 2]]
                    %21:f32[2, 2] = masked_load %3 %19 %20
                    %22:f32[2, 2] = add %21 %15
                    () = reference_write %3 %22
                in ()"},
        );
        let inputs = vec![left.clone(), right.clone(), left_tangent.clone()];
        assert_eq!(pushforward.interpret(inputs, 12), Ok(vec![matrix_product(&left_tangent, &right)]));

        // The tangent `dl · r + l · dr` is accumulated along the same axis, so it has a pushforward again.
        let pushforward = definition.verify().unwrap().pushforward(&[0, 1]).unwrap();
        let expected = matrix_product(&left_tangent, &right) + matrix_product(&left, &right_tangent);
        let inputs = vec![left, right, left_tangent.clone(), right_tangent.clone()];
        assert_eq!(pushforward.interpret(inputs.clone(), 12), Ok(vec![expected]));

        let second = pushforward.verify().unwrap().pushforward(&[0, 1]).unwrap();
        let [left_direction, right_direction] = [integer_matrix([3, 5], 2), integer_matrix([5, 3], 7)];
        let expected =
            matrix_product(&left_tangent, &right_direction) + matrix_product(&left_direction, &right_tangent);
        assert_eq!(second.interpret([inputs, vec![left_direction, right_direction]].concat(), 12), Ok(vec![expected]),);
    }

    #[test]
    fn test_verified_kernel_pushforward_carry_axis_batched() {
        // A batched body reaches its windows through views that remove the batch axis.
        let [left, right] = [integer_matrix([2 * 3, 5], 1), integer_matrix([2 * 5, 3], 3)];
        let [left, right] = [left.reshape([2, 3, 5]).unwrap(), right.reshape([2, 5, 3]).unwrap()];
        let definition = tiled_product_definition(&integer_matrix([3, 5], 0), &integer_matrix([5, 3], 0));
        let batched = definition.batched(2, &[Some(0); 3], 24).unwrap();
        let pushforward = batched.verify().unwrap().pushforward(&[0]).unwrap();
        let expected = batched.interpret(vec![left.clone(), right.clone()], 24).unwrap();
        let primal = Array::vector(vec![1f32; 30]).unwrap().reshape([2, 3, 5]).unwrap();
        assert_eq!(pushforward.interpret(vec![primal, right, left], 24), Ok(expected));
    }

    #[test]
    fn test_verified_kernel_pushforward_carry_axis_masks() {
        #[kernel(crate = "crate", grid(i = 2, k = sequential(2)))]
        fn masked_sum<const FORM: usize>(
            #[input(data_type = F32, rank = 2, block = [1, 2], index = [k, i], boundary = masked)] x: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] z: &mut Array,
        ) {
            let value = x.load_or(0.0).reshape([2]);
            if k == 0 {
                y.store(zeros::<f32>([2]));
                z.store(zeros::<f32>([2]));
            }
            y.store_where(y.load_or(5.0) + value, y.window_mask());
            #[specialize]
            if FORM == 0 {
                z.accumulate(value);
            }
            #[specialize]
            if FORM == 1 {
                z.store(select(y.window_mask(), z.load(), zeros::<f32>([2])) + value);
            }
        }

        let x_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let definition = masked_sum::definition::<0>(&x_type).unwrap();
        let pushforward = definition.verify().unwrap().pushforward(&[0]).unwrap();
        let tangent = Array::vector(vec![1f32, 2., 3., 10., 20., 30.]).unwrap().reshape([2, 3]).unwrap();
        assert_eq!(
            pushforward.interpret(vec![integer_matrix([2, 3], 0), tangent], 4),
            Ok(vec![Array::vector(vec![11f32, 22., 33.]).unwrap(), Array::vector(vec![11f32, 22., 33., 0.]).unwrap()]),
        );

        // The mask of `y` does not select all elements of `z`, so the second step drops one of them.
        let definition = masked_sum::definition::<1>(&x_type).unwrap();
        assert_eq!(
            definition.verify().unwrap().pushforward(&[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "kernel pushforwards and transposes require that the steps of grid axis 1 after the first \
                          one only add to output 1 (e.g., with `accumulate`) and do not use its contents in another \
                          way, and that any loop that adds to it is unrolled with `#[unroll]`"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pushforward_carry_axis_invalid() {
        // Each form does something else than adding to `total` in the steps after the first one.
        #[kernel(crate = "crate", grid(i = sequential(x.shape()[0] / 2)))]
        fn reused<const FORM: usize>(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [2])] total: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [2], index = [i])] copy: &mut Array,
        ) {
            let value = x.load();
            copy.store(value);
            if i == 0 {
                total.store(value);
            }
            #[specialize]
            if FORM == 0 {
                total.store(value);
            }
            #[specialize]
            if FORM == 1 {
                total.store(total.load() * 0.5 + value);
            }
            #[specialize]
            if FORM == 2 {
                if i == 1 {
                    total.store(zeros::<f32>([2]));
                }
                total.accumulate(value);
            }
            #[specialize]
            if FORM == 3 {
                total.accumulate(value);
                copy.store(total.load());
            }
            #[specialize]
            if FORM == 4 {
                total.store(total.load().maximum(value));
            }
            #[specialize]
            if FORM == 5 {
                total.store((total.load() + value).round());
            }
            #[specialize]
            if FORM == 6 {
                total.accumulate(total.load() + value);
            }
            #[specialize]
            if FORM == 7 {
                let previous = total.load();
                total.slice([0..1]).store(x.slice([0..1]).load());
                copy.store(total.load());
                total.store(previous + value);
            }
            #[specialize]
            if FORM == 8 {
                total.store(total.slice([1..2]).load() + value);
            }
            #[specialize]
            if FORM == 9 {
                total.store(value - total.load());
            }
            #[specialize]
            if FORM == 10 {
                for _step in 0..2 {
                    total.accumulate(value);
                }
            }
            #[specialize]
            if FORM == 11 {
                if i == 2 {
                    total.accumulate(value);
                } else {
                    total.store(value);
                }
            }
            #[specialize]
            if FORM == 12 {
                let sum = total.load() + value;
                total.store(value);
                copy.store(sum);
            }
        }

        let vector = ArrayType::new_static(DataType::F32, [8]);
        for definition in [
            reused::definition::<0>(&vector),
            reused::definition::<1>(&vector),
            reused::definition::<2>(&vector),
            reused::definition::<3>(&vector),
            reused::definition::<4>(&vector),
            reused::definition::<5>(&vector),
            reused::definition::<6>(&vector),
            reused::definition::<7>(&vector),
            reused::definition::<8>(&vector),
            reused::definition::<9>(&vector),
            reused::definition::<10>(&vector),
            reused::definition::<11>(&vector),
            reused::definition::<12>(&vector),
        ] {
            let definition = definition.unwrap();
            let verified = definition.verify().unwrap();
            for error in [verified.pushforward(&[0]).err(), verified.transpose(&[0], &[0]).err()] {
                assert_eq!(
                    error,
                    Some(KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                        message: "kernel pushforwards and transposes require that the steps of grid axis 0 after the \
                                  first one only add to output 0 (e.g., with `accumulate`) and do not use its \
                                  contents in another way, and that any loop that adds to it is unrolled with \
                                  `#[unroll]`"
                            .to_owned(),
                    }))),
                );
            }
        }
    }

    #[test]
    fn test_verified_kernel_pushforward_invalid() {
        // The steps store separate windows, but only an enumeration of the grid can prove that.
        #[kernel(crate = "crate", grid(i = sequential(x.shape()[0])))]
        fn reversed(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], start = [x.shape()[0] - 1 - i])]
            y: &mut Array,
        ) {
            y.store(x.load());
        }

        let definition = reversed::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        assert_eq!(
            definition.verify().unwrap().pushforward(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel pushforwards and transposes support a sequential grid axis only if verification \
                          recognizes a tiling of every output, which is not the case for output 0, so make the axis \
                          parallel or select the blocks of the output with `index`"
                    .to_owned(),
            },
        );

        #[kernel(crate = "crate", grid(i = 2))]
        fn reused(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]);
            y.store(tiles.load([i]) * x.load().sum([0]).broadcast([2], []));
        }

        #[kernel(crate = "crate", grid(i = 2))]
        fn sliced(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let half = x.slice([0..2]);
            let tiles = half.tiles([2]).pad(0.0);
            y.store(tiles.load([i]));
        }

        #[kernel(crate = "crate", grid(i = 2))]
        fn halves(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([1]);
            y.store(tiles.load([0]).broadcast([2], [0]));
        }

        let vector = ArrayType::new_static(DataType::F32, [4]);
        for (definition, reason) in [
            (reused::definition(&vector), "the body loads tiles from it and also accesses it in another way"),
            (sliced::definition(&vector), "the body loads tiles from a part of a window"),
            (halves::definition(&vector), "the body loads tiles from a window that is not the whole array"),
        ] {
            assert_eq!(
                definition.unwrap().verify().unwrap().pushforward(&[0]).unwrap_err(),
                KernelTransformError::Unsupported {
                    message: format!("a kernel cannot be differentiated with respect to input 0 because {reason}"),
                },
            );
        }

        #[kernel(crate = "crate")]
        fn tiled_output(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4])] y: &mut Array,
        ) {
            y.store(x.load());
            let tiles = y.tiles([2]);
            tiles.store([1], x.slice([0..2]).load());
        }

        #[kernel(crate = "crate")]
        fn swapped(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4])] y: &mut Array,
        ) {
            y.store(x.load());
            let previous = y.swap_where(x.load(), x.load() > 0.0, 0.0);
            y.store(previous * 2.0);
        }

        #[kernel(crate = "crate")]
        fn accumulated(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4])] y: &mut Array,
        ) {
            y.store(zeros::<f32>([4]));
            y.atomic_accumulate_where(x.load(), y.window_mask());
        }

        #[kernel(crate = "crate", grid(i = 3))]
        fn reloaded(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [5], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(0.0);
            y.store(tiles.load([i]));
            if i > 0 {
                y.store(y.load_or(0.0) * 2.0);
            }
        }

        // The signed loop index needs an ordered check before it can become a dimension.
        #[kernel(crate = "crate", grid(i = 2))]
        fn weighted(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
            #[input(data_type = F32, rank = 1)] weights: &Array,
        ) {
            let x_tiles = x.tiles([2]);
            let weight_tiles = weights.tiles([2]);
            let value = x_tiles.load([i]);
            let mut total = zeros::<f32>([2]);
            for step in 0..2 {
                total += value * weight_tiles.load([step]);
            }
            y.store(total);
        }

        let definition = weighted::definition(&vector, &vector).unwrap();
        let verified = definition.verify().unwrap();
        for error in [verified.pushforward(&[0]).err(), verified.transpose(&[0], &[0]).err()] {
            assert_eq!(
                error,
                Some(KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                    message: "kernel pushforwards and transposes cannot split a loop with an ordered assertion in \
                              `dimension_from_scalar`, so use indices with proven bounds"
                        .to_owned(),
                }))),
            );
        }

        #[kernel(crate = "crate", grid(i = 3))]
        fn filled(
            #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
            #[output(data_type = F32, shape = [5], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let mut value = x.load_or(0.0);
            if value.sum([0]) > 0.0 {
                value = x.load_or(1.0);
            }
            y.store(value);
        }

        let copied = KernelDefinition::trace(copy_call(vector.clone()), |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[0], &scratch)?;
            context.wait(&token)?;
            references[1].write(&scratch.read()?)
        });
        let nested =
            "in a loop or a condition that uses a differentiated input or an output (`#[unroll]` avoids a loop)";
        for (definition, operation) in [
            (tiled_output::definition(&vector), "`tile_store`"),
            (swapped::definition(&vector), "`masked_swap`"),
            (accumulated::definition(&vector), "`masked_atomic_add_update`"),
            (copied, "`scratch`"),
            (filled::definition(&ArrayType::new_static(DataType::F32, [5])), &format!("`masked_load` {nested}")),
            (reloaded::definition(&ArrayType::new_static(DataType::F32, [5])), &format!("`masked_load` {nested}")),
        ] {
            let definition = definition.unwrap();
            let verified = definition.verify().unwrap();
            for error in [verified.pushforward(&[0]).err(), verified.transpose(&[0], &[0]).err()] {
                assert_eq!(
                    error,
                    Some(KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                        message: format!("kernel pushforwards and transposes do not support {operation}"),
                    }))),
                );
            }
        }

        let operation = TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] };
        let extension = KernelDefinition::trace(copy_call(vector), |(references, _)| {
            references[0].context().bind(KernelOperation::Extension(operation), vec![], &references)?;
            Ok(())
        })
        .unwrap();
        let verified = extension.verify().unwrap();
        for error in [verified.pushforward(&[0]).err(), verified.transpose(&[0], &[0]).err()] {
            assert_eq!(
                error,
                Some(KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                    message: "kernel pushforwards and transposes do not support `test_copy_into`".to_owned(),
                }))),
            );
        }
    }

    #[test]
    fn test_verified_kernel_transpose() {
        #[kernel(crate = "crate")]
        fn combine(
            #[input(data_type = F32, rank = 0)] a: &Array,
            #[input(data_type = F32, rank = 0)] u: &Array,
            #[input(data_type = F32, rank = 0)] b: &Array,
            #[input(data_type = F32, rank = 0)] v: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = F32, shape = [])] y: &mut Array,
            #[output(data_type = F32, shape = [])] z: &mut Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
        ) {
            y.store(a.load() * u.load() + b.load() * v.load() + a.load());
            z.store(a.load() * v.load());
            saved.store(index.load());
        }

        // The constant term `a` of `y` has no effect. The integer arrays are selected but have no cotangents, so the
        // integer remains an input. The output `z` is not selected.
        let scalar = ArrayType::scalar(DataType::F32);
        let index = ArrayType::scalar(DataType::I32);
        let definition = combine::definition(&scalar, &scalar, &scalar, &scalar, &index).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[3, 4, 1], &[2, 0]).unwrap();
        let [kernel] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            kernel.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[]>, %1:ref<f32[]>, %2:ref<i32[]>, %3:ref<f32[]>, %4:ref<f32[]>, %5:ref<f32[]> .
                let %6:f32[] = reference_read %3
                    %7:f32[] = reference_read %0
                    %8:f32[] = reference_read %1
                    %9:f32[] = mul %8 %6
                    %10:f32[] = mul %7 %6
                    () = reference_write %4 %9
                    () = reference_write %5 %10
                in ()"},
        );

        let [a, b, cy] = [2f32, 3., 7.].map(|value| Array::scalar(value).unwrap());
        assert_eq!(
            transpose.interpret(vec![a, b, Array::scalar(4i32).unwrap(), cy], 1),
            Ok(vec![Array::scalar(21f32).unwrap(), Array::scalar(14f32).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_transpose_control_flow() {
        #[kernel(crate = "crate")]
        fn selected(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[output(data_type = F32, shape = [])] choice: &mut Array,
            #[output(data_type = F32, shape = [])] product: &mut Array,
        ) {
            if x.load() > 0.0 {
                choice.store(y.load());
            } else {
                choice.store(x.load());
            }
            product.store(x.load() * y.load());
        }

        // The condition does not contribute to the second output. Its second branch does not depend on `y`.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = selected::definition(&scalar, &scalar).unwrap();
        let verified = definition.verify().unwrap();
        for (x, output, expected) in [(3f32, 0, 7f32), (-3., 0, 0.), (3., 1, 21.), (-3., 1, -21.)] {
            let transpose = verified.transpose(&[1], &[output]).unwrap();
            let inputs = [x, 7.].map(|value| Array::scalar(value).unwrap());
            assert_eq!(transpose.interpret(inputs.to_vec(), 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }
    }

    #[test]
    fn test_verified_kernel_transpose_loop_with_zero_cotangent() {
        #[kernel(crate = "crate")]
        fn signed(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let mut value = base;
            for step in 0..2 {
                value = value * 2.0;
            }
            output.store(base + value.sign());
        }

        // The forward computation needs the loop, but only the first term contributes to the cotangent of `x`.
        let definition = signed::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        let seed = Array::scalar(7f32).unwrap();
        assert_eq!(transpose.interpret(vec![seed.clone()], 1), Ok(vec![seed]));
    }

    #[test]
    fn test_verified_kernel_transpose_masked_loads() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn scaled(
            #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] w: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            y.store(x.load_or(2.0).sum([0]).broadcast([2], []) * w.load_or(1.0));
        }

        // The fill value of `x` is a constant term, which has no effect on the transpose. A cotangent is in the memory
        // of its primal but has no explicit layout.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let host_vector = vector.clone().with_memory(Memory::Host { pinned: true });
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        for (r#type, cotangent_type) in [
            (vector.clone(), vector.clone()),
            (vector.clone().with_layout(layout), vector.clone()),
            (host_vector.clone(), host_vector),
        ] {
            let array = |r#type: &ArrayType, values: Vec<f32>| {
                Array::from_logical_bytes(r#type.clone(), &Array::vector(values).unwrap().logical_bytes()).unwrap()
            };
            let definition = scaled::definition(&r#type, &r#type).unwrap();
            let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
            let cotangent_input = transpose.definitions()[0].operation().parameters()[1].r#type().into_owned();
            let cotangents = array(&cotangent_input, vec![1., 10., 100.]);
            assert_eq!(
                transpose.interpret(vec![array(&r#type, vec![2., 3., 4.]), cotangents], 2),
                Ok(vec![array(&cotangent_type, vec![32., 32., 400.])]),
            );
        }
    }

    #[test]
    fn test_verified_kernel_transpose_sequential_axis() {
        #[kernel(crate = "crate", grid(i = sequential(y.shape()[0])))]
        fn broadcast(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] y: &Array,
            #[output(data_type = F32, shape = [y.shape()[0]], block = [1], index = [i])] output: &mut Array,
        ) {
            output.store(x.load() * y.load());
        }

        // Every step reads the same window of `x`, so their cotangents add up.
        let definition = broadcast::definition(
            &ArrayType::new_static(DataType::F32, [1]),
            &ArrayType::new_static(DataType::F32, [3]),
        )
        .unwrap();
        let transpose = definition.verify().unwrap().transpose(&[0], &[0]).unwrap();
        let inputs = [vec![2f32, 3., 5.], vec![1., 10., 100.]].map(|values| Array::vector(values).unwrap());
        assert_eq!(transpose.interpret(inputs.to_vec(), 3), Ok(vec![Array::vector(vec![532f32]).unwrap()]));
    }

    #[test]
    fn test_verified_kernel_transpose_invalid() {
        #[kernel(crate = "crate")]
        fn product(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            output.store(x.load() * y.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = product::definition(&scalar, &scalar).unwrap();
        let verified = definition.verify().unwrap();
        for (inputs, outputs, message) in [
            (&[1, 1][..], &[0][..], "invalid or repeated kernel differentiation input 1"),
            (&[2], &[0], "invalid or repeated kernel differentiation input 2"),
            (&[0], &[0, 0], "invalid or repeated kernel differentiation output 0"),
            (&[0], &[1], "invalid or repeated kernel differentiation output 1"),
        ] {
            assert_eq!(
                verified.transpose(inputs, outputs).unwrap_err(),
                KernelTransformError::Unsupported { message: message.to_owned() },
            );
        }

        assert_eq!(
            copy_definition().verify().unwrap().transpose(&[0], &[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation does not support read-write parameters".to_owned(),
            },
        );

        // The product is linear in each input but not in both together.
        assert_eq!(
            verified.transpose(&[0, 1], &[0]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "operation `mul` does not support transposition for input pattern [left = linear, right = \
                          linear]"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pullback() {
        #[kernel(crate = "crate", grid(i = x.shape()[0].div_ceil(2)))]
        fn square(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [2], index = [i])] y: &mut Array,
        ) {
            let value = x.load();
            y.store(value * value);
        }

        let definition = square::definition(&ArrayType::new_static(DataType::F32, [6])).unwrap();
        let verified = definition.verify().unwrap();
        let transpose = verified.pullback(&[0], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            pullback.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]>, %3:dimension<program_0 ∈ [0, 3)> .
                let %4:f32[2] = reference_read %1
                    %5:f32[2] = reference_read %0
                    %6:f32[2] = mul %5 %4
                    %7:f32[2] = mul %5 %4
                    %8:f32[2] = add %6 %7
                    () = reference_write %2 %8
                in ()"},
        );
        let x = Array::vector(vec![1f32, -2., 3., 4., -5., 6.]).unwrap();
        let cotangent = Array::vector(vec![1f32, 2., 3., -4., 5., 0.5]).unwrap();
        assert_eq!(
            pullback.interpret(vec![x, cotangent], 3),
            Ok(vec![Array::vector(vec![2f32, -8., 18., -32., -50., 6.]).unwrap()]),
        );

        let pushforward = verified.pushforward(&[0]).unwrap();
        let transpose = pushforward.verify().unwrap().transpose(&[1], &[0]).unwrap();
        let [transpose] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(transpose.operation(), pullback.operation());
        assert_eq!(transpose.body().to_string(), pullback.body().to_string());
        assert_eq!(transpose.semantic_key().unwrap(), pullback.semantic_key().unwrap());
    }

    #[test]
    fn test_verified_kernel_pullback_selection() {
        #[kernel(crate = "crate")]
        fn mixed(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[input(data_type = F32, rank = 0)] unused: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[output(data_type = F32, shape = [])] constant: &mut Array,
            #[output(data_type = F32, shape = [])] product: &mut Array,
            #[output(data_type = F32, shape = [])] square: &mut Array,
        ) {
            saved.store(index.load());
            constant.store(1f32);
            product.store(x.load() * y.load());
            square.store(x.load() * x.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = mixed::definition(&scalar, &ArrayType::scalar(DataType::I32), &scalar, &scalar).unwrap();
        let verified = definition.verify().unwrap();
        let [x, y, unused] = [2f32, 3., 9.].map(|value| Array::scalar(value).unwrap());
        let primals = [x, Array::scalar(4i32).unwrap(), y, unused];

        // The cotangents of the inputs come in selection order without the integer input, and an output that is not
        // selected contributes nothing.
        for (outputs, seeds, expected) in [
            (&[3, 0, 2, 1][..], &[5f32, 7., 11.][..], [0f32, 14., 41.]),
            (&[2], &[7.], [0., 14., 21.]),
            (&[1], &[11.], [0., 0., 0.]),
            (&[], &[], [0., 0., 0.]),
        ] {
            let pullback = verified.pullback(&[3, 2, 1, 0], outputs).unwrap();
            let seeds = seeds.iter().map(|&seed| Array::scalar(seed).unwrap());
            assert_eq!(
                pullback.interpret(primals.iter().cloned().chain(seeds).collect(), 1),
                Ok(expected.map(|value| Array::scalar(value).unwrap()).to_vec()),
            );
        }

        assert_eq!(
            verified.pullback(&[0], &[4]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "invalid or repeated kernel differentiation output 4".to_owned(),
            },
        );
    }

    #[test]
    fn test_verified_kernel_pullback_second_derivative() {
        #[kernel(crate = "crate")]
        fn modulated(
            #[input(data_type = F64, rank = 1)] x: &Array,
            #[output(data_type = F64, shape = [x.shape()[0]])] y: &mut Array,
        ) {
            y.store(x.load().sin() * x.load());
        }

        let definition = modulated::definition(&ArrayType::new_static(DataType::F64, [3])).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let second = pullback.definitions()[0].verify().unwrap().jvp(&[0]).unwrap();

        // The pullback computes `c * (cos(x) * x + sin(x))` for the cotangent `c`. The tolerance allows for a different
        // order of the operations.
        let x = [0.5f64, -1.25, 3.];
        let cotangents = [2f64, 1., -3.];
        let tangents = [1f64, -2., 0.5];
        let inputs = [x, cotangents, tangents].map(|values| Array::vector(values.to_vec()).unwrap());
        let outputs = second.interpret(inputs.to_vec(), 1).unwrap();
        let outputs = outputs.iter().map(|output| output.elements::<f64>().unwrap()).collect::<Vec<_>>();
        for (index, ((x, cotangent), tangent)) in x.into_iter().zip(cotangents).zip(tangents).enumerate() {
            let first = cotangent * (x.cos() * x + x.sin());
            let second = cotangent * tangent * (2. * x.cos() - x * x.sin());
            assert!((outputs[0][index] - first).abs() < 1e-12);
            assert!((outputs[1][index] - second).abs() < 1e-12);
        }
    }

    #[test]
    fn test_verified_kernel_pullback_carry_axis() {
        // The transpose accumulates the cotangent of each matrix along the axis that its windows do not use. The small
        // matrices leave enough memory for a leading axis instead.
        for (size, expected) in
            [(3, vec![[Parallel; 3]]), (17, vec![[Sequential, Parallel, Parallel], [Parallel, Sequential, Parallel]])]
        {
            let [left, right] = [integer_matrix([size, 5], 1), integer_matrix([5, size], 3)];
            let cotangent = integer_matrix([size, size], 5);
            let definition = tiled_product_definition(&left, &right);
            let pullback = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
            let grids = pullback.definitions().iter().map(|definition| definition.operation().grid().axes());
            let executions = grids.map(|axes| axes.iter().map(|axis| axis.execution()).collect::<Vec<_>>());
            assert_eq!(executions.collect::<Vec<_>>(), expected);
            let inputs = vec![left.clone(), right.clone(), cotangent.clone()];
            let left_cotangent = matrix_product(&cotangent, &right.transpose([1, 0]).unwrap());
            let right_cotangent = matrix_product(&left.transpose([1, 0]).unwrap(), &cotangent);
            assert_eq!(pullback.interpret(inputs.clone(), 243), Ok(vec![left_cotangent, right_cotangent]));

            // The last kernel computes `c · rᵀ` along a carry axis. Its pullback maps `u` to `uᵀ · c` and `u · r`.
            let [_, last] = pullback.definitions() else { continue };
            let second = last.verify().unwrap().pullback(&[1, 2], &[0]).unwrap();
            let direction = integer_matrix([size, 5], 2);
            let expected = vec![
                matrix_product(&direction.transpose([1, 0]).unwrap(), &cotangent),
                matrix_product(&direction, &right),
            ];
            assert_eq!(second.interpret([inputs, vec![direction]].concat(), 243), Ok(expected));
        }
    }

    #[test]
    fn test_verified_kernel_pullback_carry_axis_slices() {
        #[kernel(crate = "crate", grid(i = left.shape()[0].div_ceil(2), j = right.shape()[1].div_ceil(2)))]
        fn unrolled_product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [2, 2], index = [i, j],
                boundary = masked)]
            y: &mut Array,
        ) {
            let left_tiles = left.tiles([2, 2]).pad(0.0);
            let right_tiles = right.tiles([2, 2]).pad(0.0);
            let mut total = zeros::<f32>([2, 2]);
            #[unroll]
            for index in 0..left.shape()[1].div_ceil(2) {
                total += left_tiles.load([i, index]).dot::<f32>(right_tiles.load([index, j]));
            }
            y.store(total);
        }
        #[kernel(crate = "crate", grid(i = indices.shape()[0]))]
        fn lookup(
            #[input(data_type = F32, rank = 2)] table: &Array,
            #[input(data_type = I32, rank = 1, block = [1], index = [i])] indices: &Array,
            #[output(data_type = F32, shape = [indices.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let row = table.dynamic_index(0, indices.load().reshape([])).load();
            y.store(row.sum([0]).broadcast([1], []));
        }

        // Every step of a carry axis adds three blocks to different slices of a window, the last of which extends past
        // the matrix. Such a kernel still only adds to its output, so it has further derivatives.
        let [left, right] = [integer_matrix([17, 5], 1), integer_matrix([5, 17], 3)];
        let cotangent = integer_matrix([17, 17], 5);
        let definition = unrolled_product::definition(&left.r#type(), &right.r#type()).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
        let [first, last] = pullback.definitions() else { panic!("expected a kernel for each input") };
        let inputs = vec![left.clone(), right.clone(), cotangent.clone()];
        let transposed = |matrix: &Array| matrix.transpose([1, 0]).unwrap();
        let expected =
            vec![matrix_product(&cotangent, &transposed(&right)), matrix_product(&transposed(&left), &cotangent)];
        assert_eq!(pullback.interpret(inputs.clone(), 81), Ok(expected));
        let body = last.body().to_string();
        let accesses = body.lines().filter(|line| line.contains("slice(")).map(str::trim).collect::<Vec<_>>();
        assert_eq!(
            accesses,
            [
                "%23:f32[2, 2] = masked_load [transforms=[slice(axes=[0:2, 4:6])]] %3 %21 %22",
                "() = reference_write [transforms=[slice(axes=[0:2, 4:6])]] %3 %24",
                "%29:f32[2, 2] = masked_load [transforms=[slice(axes=[0:2, 2:4])]] %3 %27 %28",
                "() = reference_write [transforms=[slice(axes=[0:2, 2:4])]] %3 %30",
                "%35:f32[2, 2] = masked_load [transforms=[slice(axes=[0:2, 0:2])]] %3 %33 %34",
                "() = reference_write [transforms=[slice(axes=[0:2, 0:2])]] %3 %36",
            ],
        );

        // The kernels compute `lᵀ · c` and `c · rᵀ`. Their pullbacks map `u` to `c · uᵀ` and `l · u` as well as to
        // `uᵀ · c` and `u · r`.
        let direction = integer_matrix([5, 17], 2);
        let second = first.verify().unwrap().pullback(&[0, 2], &[0]).unwrap();
        let expected = vec![matrix_product(&cotangent, &transposed(&direction)), matrix_product(&left, &direction)];
        assert_eq!(second.interpret([&inputs[..], &[direction]].concat(), 81), Ok(expected));
        let direction = integer_matrix([17, 5], 2);
        let second = last.verify().unwrap().pullback(&[1, 2], &[0]).unwrap();
        let expected = vec![matrix_product(&transposed(&direction), &cotangent), matrix_product(&direction, &right)];
        assert_eq!(second.interpret([inputs, vec![direction]].concat(), 81), Ok(expected));

        // The kernel of a table lookup adds to a row with an index from an array, which has no further derivatives.
        let table = integer_matrix([3, 2], 1);
        let indices = Array::vector((0..20).map(|index| index % 5 - 2).collect::<Vec<i32>>()).unwrap();
        let cotangent = Array::vector((0..20).map(|value| value as f32).collect::<Vec<_>>()).unwrap();
        let definition = lookup::definition(&table.r#type(), &indices.r#type()).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let expected = Array::vector(vec![38f32, 38., 72., 72., 80., 80.]).unwrap().reshape([3, 2]).unwrap();
        assert_eq!(pullback.interpret(vec![table, indices, cotangent], 20), Ok(vec![expected]));
        assert_eq!(
            pullback.definitions()[0].verify().unwrap().pushforward(&[2]).map(drop).map_err(|error| error.to_string()),
            Err("kernel pushforwards and transposes require that the steps of grid axis 0 after the first one only add \
                 to output 0 (e.g., with `accumulate`) and do not use its contents in another way, and that any loop \
                 that adds to it is unrolled with `#[unroll]`"
                .to_owned()),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_carry_axis_initial_values() {
        // The first step stores the bias, either before it adds its own block or together with it.
        #[kernel(crate = "crate", grid(i = x.shape()[1], k = sequential(x.shape()[0])))]
        fn biased<const FORM: usize>(
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [k, i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] bias: &Array,
            #[output(data_type = F32, shape = [x.shape()[1]], block = [1], index = [i])] y: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[0], x.shape()[1]], block = [1, 1], index = [k, i])]
            z: &mut Array,
        ) {
            let square = (x.load() * x.load()).reshape([1]);
            z.store(x.load() * 3.0);
            #[specialize]
            if FORM == 0 {
                if k == 0 {
                    y.store(bias.load());
                }
                y.accumulate(square);
            }
            #[specialize]
            if FORM == 1 {
                if k > 0 {
                    y.store(square + y.load());
                } else {
                    y.store(bias.load() + square);
                }
            }
            #[specialize]
            if FORM == 2 {
                if k < 1 {
                    y.store(bias.load());
                }
                y.store(y.load() - (-square));
            }
            #[specialize]
            if FORM == 3 {
                if k <= 0 {
                    y.store(bias.load() + square);
                } else {
                    if k == 1 {
                        y.accumulate(square);
                    } else {
                        y.store(y.load() + square);
                    }
                }
            }
        }

        // The kernel computes `y = bias + sum_k x[k]²` and `z = 3 x`. There is no carry axis if it has a single step.
        let matrix = |values: &[f32]| Array::vector(values.to_vec()).unwrap().reshape([values.len() / 2, 2]).unwrap();
        let vector = |values: &[f32]| Array::vector(values.to_vec()).unwrap();
        let x = [1f32, 2., 3., 4., 5., 6.];
        let x_tangent = [1f32, 0., -1., 2., 3., 1.];
        let z_cotangent = [1f32, 10., 2., 20., 3., 30.];
        for (count, y_tangent, x_cotangent) in
            [(6, [33f32, 48.], vec![17f32, 58., 48., 116., 79., 174.]), (2, [9., 20.], vec![17., 58.])]
        {
            let types = [vec![count / 2, 2], vec![2]].map(|shape| ArrayType::new_static(DataType::F32, shape));
            for definition in [
                biased::definition::<0>(&types[0], &types[1]),
                biased::definition::<1>(&types[0], &types[1]),
                biased::definition::<2>(&types[0], &types[1]),
                biased::definition::<3>(&types[0], &types[1]),
            ] {
                let definition = definition.unwrap();
                let verified = definition.verify().unwrap();
                let primals = vec![matrix(&x[..count]), vector(&[7., 8.])];
                let tangents = vec![matrix(&x_tangent[..count]), vector(&[7., 20.])];
                let z_tangent = x_tangent[..count].iter().map(|value| 3. * value).collect::<Vec<_>>();
                assert_eq!(
                    verified.pushforward(&[0, 1]).unwrap().interpret([primals.clone(), tangents].concat(), 6),
                    Ok(vec![vector(&y_tangent), matrix(&z_tangent)]),
                );

                let cotangents = vec![vector(&[7., 7.]), matrix(&z_cotangent[..count])];
                assert_eq!(
                    verified.pullback(&[0, 1], &[0, 1]).unwrap().interpret([primals, cotangents].concat(), 6),
                    Ok(vec![matrix(&x_cotangent), vector(&[7., 7.])]),
                );
            }
        }
    }

    #[test]
    fn test_verified_kernel_pullback_carry_axes() {
        // Each output accumulates along the axis that selects the blocks of the other output.
        #[kernel(crate = "crate", grid(i = sequential(x.shape()[0]), j = sequential(x.shape()[1])))]
        fn margins(
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [i, j])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] rows: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[1]], block = [1], index = [j])] columns: &mut Array,
        ) {
            let square = (x.load() * x.load()).reshape([1]);
            if j == 0 {
                rows.store(zeros::<f32>([1]));
            }
            if i == 0 {
                columns.store(zeros::<f32>([1]));
            }
            rows.accumulate(square);
            columns.accumulate(square * 10.0);
        }

        // The derivatives are `rows[i] = sum_j 2 x[i, j] dx[i, j]` and `columns[j] = sum_i 20 x[i, j] dx[i, j]`.
        let matrix = |values: [f32; 6]| Array::vector(values.to_vec()).unwrap().reshape([2, 3]).unwrap();
        let vector = |values: &[f32]| Array::vector(values.to_vec()).unwrap();
        let x = matrix([1., 2., 3., 4., 5., 6.]);
        let definition = margins::definition(&x.r#type()).unwrap();
        let verified = definition.verify().unwrap();
        assert_eq!(
            verified.pushforward(&[0]).unwrap().interpret(vec![x.clone(), matrix([1., 0., 2., 0., 1., 1.])], 6),
            Ok(vec![vector(&[14., 22.]), vector(&[20., 100., 240.])]),
        );
        assert_eq!(
            verified
                .pullback(&[0], &[0, 1])
                .unwrap()
                .interpret(vec![x, vector(&[1., 2.]), vector(&[1., 0., 3.])], 6),
            Ok(vec![matrix([22., 4., 186., 96., 20., 384.])]),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_partial_stores() {
        #[kernel(crate = "crate")]
        fn pieces(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] y: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
        ) {
            output.slice([0..1]).store(x.slice([1..2]).load() * y.slice([0..1]).load());
            output.slice([1..3]).store(x.slice([0..2]).load() + y.slice([1..3]).load());
            output.store(output.load() * y.load());
        }

        // Compare both sides of `<J v, u> = <v, Jᵀ u>` for directions without any symmetry. All values are integers.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let definition = pieces::definition(&vector, &vector).unwrap();
        let verified = definition.verify().unwrap();
        let pushforward = verified.pushforward(&[0, 1]).unwrap();
        let pullback = verified.pullback(&[0, 1], &[0]).unwrap();
        pushforward.verify().unwrap();

        let primals = [vec![2f32, 3., 5.], vec![7., 11., 13.]].map(|values| Array::vector(values).unwrap());
        let tangents = [vec![1f32, -2., 4.], vec![3., 5., -6.]].map(|values| Array::vector(values).unwrap());
        let cotangent = Array::vector(vec![2f32, -1., 3.]).unwrap();
        let outputs = pushforward.interpret([primals.clone(), tangents.clone()].concat(), 1).unwrap();
        let cotangents = pullback.interpret([primals.to_vec(), vec![cotangent.clone()]].concat(), 1).unwrap();
        assert_eq!(
            cotangents,
            vec![Array::vector(vec![-11f32, 137., 0.]).unwrap(), Array::vector(vec![84f32, -24., 87.]).unwrap()],
        );

        let inner_product = |left: &[Array], right: &[Array]| {
            left.iter()
                .zip(right)
                .flat_map(|(left, right)| {
                    left.elements::<f32>().unwrap().into_iter().zip(right.elements::<f32>().unwrap())
                })
                .map(|(left, right)| left * right)
                .sum::<f32>()
        };
        assert_eq!(inner_product(&outputs, &[cotangent]), inner_product(&tangents, &cotangents));
    }

    #[test]
    fn test_verified_kernel_pullback_control_flow() {
        #[kernel(crate = "crate")]
        fn rectified(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] y: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let base = x.load();
            let factor = y.load();
            let mut scale = factor;
            let mut total = base;
            for step in 0..2 {
                scale = scale * factor;
                total = total + base;
            }
            if base > 0.0 {
                total = total * x.load() * y.load();
            }
            output.store(total);
            output.store(output.load() * scale);
        }

        // The kernel computes `3x² y⁴` for a positive `x` and `3x y³` otherwise. The tangent of `total` accumulates
        // a sum. The updates of `scale` depend only on `y` and need no tangent with respect to `x`.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = rectified::definition(&scalar, &scalar).unwrap();
        let verified = definition.verify().unwrap();
        let pullback = verified.pullback(&[0], &[0]).unwrap();
        for (x, y, expected) in [(3f32, 2f32, 1440f32), (-3., 2., 120.)] {
            let inputs = [x, y, 5.].map(|value| Array::scalar(value).unwrap());
            assert_eq!(pullback.interpret(inputs.to_vec(), 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }

        // In contrast, each step multiplies the tangent of `scale` by `y`.
        assert_eq!(
            verified.pullback(&[1], &[0]).unwrap_err(),
            KernelTransformError::Differentiation(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "`while` transposition requires additive linear state, but state 6 changes its cotangent"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_loop_with_tile_loads() {
        let definition = attention_definition::<0>();
        let pullback = definition.verify().unwrap().pullback(&[2, 0, 1], &[0]).unwrap();
        let [kernel] = pullback.definitions() else { panic!("expected a single kernel") };

        // Each visited tile contributes to the keys and values. The scalar query needs only a single final write.
        let reductions = kernel.body().entry_region_ref().instructions_in_closure().filter(|(_, instruction)| {
            matches!(instruction.operation(), KernelOperation::TileStore(store) if store.is_reduction())
        });
        assert_eq!(reductions.count(), 2);
        assert_eq!(
            kernel.verify().unwrap().jvp(&[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "kernel differentiation does not support read-write parameters".to_owned(),
            },
        );

        // Count visits per element in the array reference. The last element stands for all padding, including the
        // second half of tile one. Tile zero is unvisited in the first case and visited once in the second.
        for (count, table, counts) in [
            (4, vec![1u32, 3, 1, 2], vec![0f32, 0., 2., 6.]),
            (7, vec![0, 1, 1, 3], vec![1., 1., 2., 4.]),
            (0, vec![0, 1, 1, 3], vec![0., 0., 0., 0.]),
        ] {
            let mut inputs = attention_inputs(count, 0.);
            inputs[3] = Array::vector(table).unwrap();
            let (expected, (query, keys, values)) =
                differentiate_at((inputs[0].clone(), inputs[1].clone(), inputs[2].clone()))
                    .value_and_gradient(|(query, keys, values)| {
                        let counts = query.context().lift(Array::vector(counts)?)?;
                        let keys = keys.pad(&query.fill_like(1.5f32)?, &[0], &[1], &[0])?;
                        let values = values.pad(&query.fill_like(-0.5f32)?, &[0], &[1], &[0])?;
                        let weights = (query.broadcast_to([4])? * keys).exp()? * counts;
                        let denominator = weights.sum(&[0])? + query.fill_like(1f32)?;
                        Ok((weights * values).sum(&[0])? / denominator)
                    })
                    .unwrap();

            let mut actual = definition.interpret(inputs.clone(), 1).unwrap();
            inputs.push(Array::scalar(1f32).unwrap());
            actual.extend(pullback.interpret(inputs, 1).unwrap());
            assert_eq!(actual.len(), 4);
            for (actual, expected) in actual.iter().zip([expected, values, query, keys]) {
                assert_eq!(actual.r#type(), expected.r#type());
                let elements = actual.elements::<f32>().unwrap();
                for (actual, expected) in elements.into_iter().zip(expected.elements::<f32>().unwrap()) {
                    assert!((actual - expected).abs() < 1e-6, "expected {expected}, got {actual}");
                }
            }
        }
    }

    #[test]
    fn test_verified_kernel_pullback_control_flow_loads() {
        #[kernel(crate = "crate", grid(i = x.shape()[0]))]
        fn scheduled(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] y: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] compared: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] nested: &mut Array,
        ) {
            let mut limit = x.load();
            for step in 0..2 {
                limit = limit * y.load();
            }
            if limit.reshape([]) > 0.0 {
                compared.store(x.load() * 2.0);
            } else {
                compared.store(x.load());
            }

            if y.load().reshape([]) > 0.0 {
                nested.store(x.load() * 3.0);
            } else {
                if i == 1 {
                    nested.store(x.load() * y.load());
                } else {
                    nested.store(x.load());
                }
            }
        }

        // The loop computes the tangent of `limit` next to its value, and only the value is needed. A grid with a
        // single point already decides the nested condition. In both cases, the linear part would keep the loads of
        // `y`.
        for (x, y, expected) in [
            (vec![2f32], vec![-3f32], [vec![14f32], vec![7f32]]),
            (vec![2., -2., 4.], vec![-3., -5., 6.], [vec![14., 11., 26.], vec![7., -55., 39.]]),
        ] {
            let grid_size = x.len();
            let vector = ArrayType::new_static(DataType::F32, [grid_size]);
            let definition = scheduled::definition(&vector, &vector).unwrap();
            let verified = definition.verify().unwrap();
            let cotangent = [7f32, 11., 13.][..grid_size].to_vec();
            let inputs = [x, y, cotangent].map(|values| Array::vector(values).unwrap());
            for (output, expected) in expected.into_iter().enumerate() {
                let pullback = verified.pullback(&[0], &[output]).unwrap();
                assert_eq!(pullback.interpret(inputs.to_vec(), grid_size), Ok(vec![Array::vector(expected).unwrap()]));
            }
        }
    }

    #[test]
    fn test_verified_kernel_pullback_assertions() {
        // An assertion has no outputs. The kernel computes `x²`.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(copy_call(vector), |(references, _)| {
            let value = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let largest = value.reduce(&[0], ReductionKind::Max)?;
            let condition = largest.less_than(&largest.fill_like(10f32)?)?;
            condition.assert("the elements must be less than 10", &[("largest", largest)])?;
            references[1].write(&(&value * &value).into_value())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let pushforward = verified.pushforward(&[0]).unwrap();
        let pullback = verified.pullback(&[0], &[0]).unwrap();
        let vector = |values: [f32; 2]| Array::vector(values.to_vec()).unwrap();
        let inputs = vec![vector([3., 4.]), vector([1., 10.])];
        assert_eq!(pushforward.interpret(inputs.clone(), 1), Ok(vec![vector([6., 80.])]));
        assert_eq!(pullback.interpret(inputs, 1), Ok(vec![vector([6., 80.])]));

        // A pullback with no input cotangents still checks the primal input.
        let checks = verified.pullback(&[], &[0]).unwrap();
        let inputs = vec![vector([3., 12.]), vector([1., 10.])];

        // Inlining only the computation over values would discard the check.
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let arguments = inputs.iter().cloned().map(ArrayIrValue::Array).collect::<Vec<_>>();
        assert!(matches!(checks.inline(&context, &arguments), Err(ProgramError::UnsupportedOperation { .. })));

        for error in [
            pushforward.interpret(inputs.clone(), 1),
            pullback.interpret(inputs.clone(), 1),
            checks.interpret(inputs, 1),
        ] {
            assert_eq!(
                error.unwrap_err().downcast_custom::<AssertionError>(),
                Some(&AssertionError::Failed {
                    message: "the elements must be less than 10".to_owned(),
                    observations: vec![("largest".to_owned(), "12".to_owned())],
                }),
            );
        }
    }

    #[test]
    fn test_verified_kernel_pullback_tiles() {
        #[kernel(crate = "crate", grid(program = x.shape()[0].div_ceil(2)))]
        fn square_samples(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [2], index = [program], boundary = masked)]
            y: &mut Array,
        ) {
            let samples_tiles = x.tiles([2]).pad(0.0);
            let samples = samples_tiles.load([program]);
            y.store(samples * samples);
        }

        let definition = square_samples::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            pullback.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]>, %3:dimension<program_0 ∈ [0, 3)> .
                let %4:bool[] = constant [value=true]
                    %5:bool[2] = broadcast [output_type=bool[2], output_axes=[]] %4
                    %6:f32[2] = zero [type=f32[2]]
                    %7:f32[2] = masked_load %0 %5 %6
                    %8:bool[] = constant [value=true]
                    %9:bool[2] = broadcast [output_type=bool[2], output_axes=[]] %8
                    %10:f32[2] = zero [type=f32[2]]
                    %11:f32[2] = masked_load %1 %9 %10
                    %12:f32[2] = mul %7 %11
                    %13:f32[2] = mul %7 %11
                    %14:f32[2] = add %12 %13
                    () = reference_write %2 %14
                in ()
            "}
            .trim_end(),
        );
        let x = Array::vector(vec![-2f32, 1., 3., -4., 5.]).unwrap();
        let cotangents = Array::vector(vec![1f32, 10., 100., 1000., 10000.]).unwrap();
        assert_eq!(
            pullback.interpret(vec![x.clone(), cotangents], 3),
            Ok(vec![Array::vector(vec![-4f32, 20., 600., -8000., 100000.]).unwrap()]),
        );
        assert_eq!(
            pullback.interpret(vec![x, Array::vector(vec![0f32; 5]).unwrap()], 3),
            Ok(vec![Array::vector(vec![0f32; 5]).unwrap()]),
        );

        // Differentiation and batching commute.
        let batched_pullback = pullback.batched(2, &[Some(0), Some(0), Some(0)], 6).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 6).unwrap();
        let pullback_of_batched = batched.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let matrix = |values: Vec<f32>| Array::vector(values).unwrap().reshape([2, 5]).unwrap();
        let x = matrix(vec![-2., 1., 3., -4., 5., 1., 2., 3., 4., 5.]);
        let cotangents = matrix(vec![1., 10., 100., 1000., 10000., 1., 1., 1., 1., 2.]);
        let gradients = matrix(vec![-4., 20., 600., -8000., 100000., 2., 4., 6., 8., 20.]);
        let inputs = vec![x, cotangents];
        assert_eq!(batched_pullback.interpret(inputs.clone(), 6), Ok(vec![gradients.clone()]));
        assert_eq!(pullback_of_batched.interpret(inputs, 6), Ok(vec![gradients]));

        // Complete tiles need no masks, so the padding does not matter and both loads read the same window.
        #[kernel(crate = "crate", grid(i = 2))]
        fn square_complete_samples(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]);
            let padded_tiles = x.tiles([2]).pad(0.0);
            y.store(tiles.load([i]) * padded_tiles.load([i]));
        }

        let definition = square_complete_samples::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let parameters = pullback.definitions()[0].operation().parameters();
        assert_eq!(parameters[0].mapping().boundary_policy(), BoundaryPolicy::InBounds);
        assert_eq!(parameters[2].mapping().boundary_policy(), BoundaryPolicy::InBounds);
        let inputs = [[1f32, 2., 3., 4.], [1., 10., 100., 1000.]];
        let inputs = inputs.map(|values| Array::vector(values.to_vec()).unwrap());
        assert_eq!(
            pullback.interpret(inputs.to_vec(), 2),
            Ok(vec![Array::vector(vec![2f32, 40., 600., 8000.]).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_tile_padding() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn scaled_by_sum(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(2.0);
            let tile = tiles.load([i]);
            y.store(tile * tile.sum([0]).broadcast([2], []));
        }

        let definition = scaled_by_sum::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();

        // The last element of the output is `x[2] * (x[2] + 2)`, whose derivative depends on the padding.
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();
        let cotangents = Array::vector(vec![1f32, 10., 100.]).unwrap();
        assert_eq!(
            pullback.interpret(vec![x, cotangents], 2),
            Ok(vec![Array::vector(vec![24f32, 51., 800.]).unwrap()]),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_loop_accumulation() {
        // All three elements receive 1 followed by 513 contributions of 2⁻¹¹. Rounding even once before adding
        // the extra weight outside the loop loses the last contribution and rounds the final sum down.
        // The first sample also receives `-2` from a grid load. Its sum with the extra weight must stay
        // in `F32` until it is added to the loop contribution.
        for (definition, outside, expected, first) in [
            (weighted_loop_definition::<bf16>(), 1f32 / 256., 1.2578125f64, -0.74609375f64),
            (weighted_loop_definition::<f16>(), 1f32 / 2048., 1.2509765625f64, -0.7490234375f64),
        ] {
            let data_type = definition.operation().parameters()[0].r#type().data_type();
            let pullback = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
            let inputs = vec![
                Array::scalar(2f32).unwrap().converted_to(data_type).unwrap(),
                Array::vector(vec![3f32, 4.]).unwrap().converted_to(data_type).unwrap(),
                Array::scalar(0u32).unwrap(),
                Array::scalar(outside).unwrap(),
                Array::scalar(1f32).unwrap(),
            ];
            let scalar = Array::scalar(expected).unwrap().converted_to(data_type).unwrap();
            let samples = Array::vector(vec![first, expected]).unwrap().converted_to(data_type).unwrap();
            assert_eq!(pullback.interpret(inputs, 1), Ok(vec![scalar, samples]));
        }

        let definition = weighted_loop_definition::<f64>();
        let verified = definition.verify().unwrap();
        verified.pullback(&[0], &[0]).unwrap();
        assert_eq!(
            verified.pullback(&[1], &[0]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "a kernel cannot be transposed with respect to input 1 of type `f64[2]` because atomic \
                          tile additions require an `F32` accumulator"
                    .to_owned(),
            },
        );
    }

    #[test]
    fn test_verified_kernel_pullback_loop_with_batched_tiles() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn repeated(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(0.0);
            let mut total = zeros::<f32>([2]);
            for step in 0..2 {
                total += tiles.load([i]) + tiles.load([0]);
            }
            y.store(total);
        }

        // Each row [a, b, c, d] of output cotangents contributes one column [4a + 2c, 4b + 2d, 2c].
        // Both grid points add to the first tile and the second tile discards the update to its padded element.
        let definition = repeated::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let batched = definition.batched(2, &[Some(1), Some(0)], 4).unwrap();
        let pullback = batched.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let seeds = Array::matrix(2, 4, vec![1f32, 2., 3., 4., -2., 5., 1., -3.]).unwrap();
        let expected = Array::matrix(3, 2, vec![10f32, -6., 16., 14., 6., 2.]).unwrap();
        assert_eq!(pullback.interpret(vec![integer_matrix([3, 2], 0), seeds], 4), Ok(vec![expected]));
    }

    #[test]
    fn test_verified_kernel_pullback_masked_stores() {
        #[kernel(crate = "crate", grid(i = 3))]
        fn replaced(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [5], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(-1.0);
            let value = tiles.load([i]);
            y.store_where(value * 3.0, y.window_mask());
            if value.sum([0]) > 0.0 {
                y.store_where(value * value, value > 1.5);
            }
        }

        let definition = replaced::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();

        // The second masked store replaces the second and the last element of the output.
        let x = Array::vector(vec![1f32, 2., -3., 1., 5.]).unwrap();
        let cotangents = Array::vector(vec![1f32, 10., 100., 1000., 10000.]).unwrap();
        assert_eq!(
            pullback.interpret(vec![x, cotangents], 3),
            Ok(vec![Array::vector(vec![3f32, 40., 300., 3000., 100000.]).unwrap()]),
        );

        // Counts the valid elements of the window of `z`, which only a kernel with a derivative of `z` takes.
        #[kernel(crate = "crate", grid(i = 2))]
        fn counted(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] z: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(0.0);
            let value = tiles.load([i]);
            let count = select(z.window_mask(), 1.0, zeros::<f32>([2])).sum([0]);
            y.store(value * count.broadcast([2], []));
            z.store(value);
        }

        let definition = counted::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let verified = definition.verify().unwrap();
        let pullback = verified.pullback(&[0], &[0, 1]).unwrap();
        let inputs = [[1f32, 2., 3.], [1., 10., 100.], [1., 1., 1.]];
        let inputs = inputs.map(|values| Array::vector(values.to_vec()).unwrap());
        assert_eq!(pullback.interpret(inputs.to_vec(), 2), Ok(vec![Array::vector(vec![3f32, 21., 101.]).unwrap()]));
        assert_eq!(
            verified.pullback(&[0], &[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "kernel pushforwards and transposes do not support the window mask of an output of type \
                          `f32[3]` that is not selected or has no tangent"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_masked_loads() {
        // The body stores a value outside of the array, but a load gives zero there.
        #[kernel(crate = "crate", grid(i = 2))]
        fn reloaded(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
            #[output(data_type = F32, shape = [2], block = [1], index = [i])] z: &mut Array,
        ) {
            let value = x.load();
            y.store((value * value).broadcast([2], [0]));
            z.store(y.load_or(0.0).sum([0]).broadcast([1], []));
        }

        // The kernel computes `y = [x[0]², x[0]², x[1]²]` and `z = [2 x[0]², x[1]²]`.
        let definition = reloaded::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0, 1]).unwrap();
        let inputs = [vec![2f32, 3.], vec![1., 10., 100.], vec![5., 7.]].map(|values| Array::vector(values).unwrap());
        assert_eq!(pullback.interpret(inputs.to_vec(), 2), Ok(vec![Array::vector(vec![84f32, 642.]).unwrap()]));
    }

    #[test]
    fn test_verified_kernel_pullback_masked_loads_with_fallback() {
        // A mask selects between the elements of `x` and `fallback`, so each cotangent belongs to only one of them.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let inputs = [vector.clone(), ArrayType::new_static(DataType::Boolean, [3]), vector.clone()];
        let inputs = inputs.map(|input| KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap());
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), inputs.into_iter().chain([output]).collect()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].clone(), references[1].read()?, references[2].read()?];
            references[3].write(&references[0].context().bind(MaskedLoadOperation::new(), vec![], &inputs)?[0])
        })
        .unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0, 2], &[0]).unwrap();
        let [x, fallback, cotangent, x_cotangent, fallback_cotangent] =
            [[1f32, 2., 3.], [4., 5., 6.], [1., 10., 100.], [1., 0., 100.], [0., 10., 0.]]
                .map(|values| Array::vector(values.to_vec()).unwrap());
        let mask = Array::vector(vec![true, false, true]).unwrap();
        assert_eq!(
            pullback.interpret(vec![x, mask, fallback, cotangent], 1),
            Ok(vec![x_cotangent, fallback_cotangent]),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_masked_second_derivative() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn cube(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(0.0);
            let tile = tiles.load([i]);
            y.store(tile * tile * tile);
        }

        // The pullback computes `3 * x^2 * c` for the cotangent `c`, and its pullback `6 * x * c * u` for the cotangent
        // `u` of that result.
        let definition = cube::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let first = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let second = first.definitions()[0].verify().unwrap().pullback(&[0], &[0]).unwrap();
        let inputs = [[1f32, -2., 3.], [2., 3., 4.], [1., 10., 100.]];
        let inputs = inputs.map(|values| Array::vector(values.to_vec()).unwrap());
        assert_eq!(second.interpret(inputs.to_vec(), 2), Ok(vec![Array::vector(vec![12f32, -360., 7200.]).unwrap()]));
    }

    #[test]
    fn test_verified_kernel_pullback_constant_tiles() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn gathered(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] weights: &Array,
            #[input(data_type = I32, rank = 1, block = [1], index = [i], boundary = masked)] order: &Array,
            #[output(data_type = F32, shape = [4], block = [2], index = [i])] y: &mut Array,
        ) {
            let x_tiles = x.tiles([2]);
            let weight_tiles = weights.tiles([2]).pad(1.0);
            let mut weight = weight_tiles.load([order.load_or(1).reshape([])]);
            for step in 0..2 {
                weight = weight + weight_tiles.load([step]);
            }
            y.store(x_tiles.load([i]) * weight);
        }

        let definition = gathered::definition(
            &ArrayType::new_static(DataType::F32, [4]),
            &ArrayType::new_static(DataType::F32, [3]),
            &ArrayType::new_static(DataType::I32, [1]),
        )
        .unwrap();
        let verified = definition.verify().unwrap();
        let pullback = verified.pullback(&[0], &[0]).unwrap();

        // The loop adds `[10, 20] + [30, 1]` to the tile of `weights` that `order` selects. The second grid point
        // selects the tile 1 because its window of `order` is outside of the array.
        let inputs = vec![
            Array::vector(vec![1f32, 2., 3., 4.]).unwrap(),
            Array::vector(vec![10f32, 20., 30.]).unwrap(),
            Array::vector(vec![0i32]).unwrap(),
            Array::vector(vec![1f32, 10., 100., 1000.]).unwrap(),
        ];
        assert_eq!(
            pullback.interpret(inputs.clone(), 2),
            Ok(vec![Array::vector(vec![50f32, 410., 7000., 22000.]).unwrap()]),
        );

        // The derivative keeps the check that the index of a tile is not negative.
        let mut invalid_inputs = inputs.clone();
        invalid_inputs[2] = Array::vector(vec![-1i32]).unwrap();
        let error = definition.interpret(invalid_inputs[..3].to_vec(), 2).unwrap_err();
        assert_eq!(pullback.interpret(invalid_inputs, 2), Err(error));

        // Differentiating the weights would also have to split the signed index check inside the loop.
        assert_eq!(
            verified.pullback(&[1], &[0]).unwrap_err(),
            KernelTransformError::Kernel(KernelError::Program(ProgramError::UnsupportedOperation {
                message: "kernel pushforwards and transposes cannot split a loop with an ordered assertion in \
                          `dimension_from_scalar`, so use indices with proven bounds"
                    .to_owned(),
            })),
        );
    }

    #[test]
    fn test_verified_kernel_pullback_tile_lookups() {
        #[kernel(crate = "crate")]
        fn paired<T: ArrayElement, Index: ArrayElement>(
            #[input(data_type = T, rank = 1)] x: &Array,
            #[input(data_type = Index, rank = 1)] positions: &Array,
            #[output(data_type = F32, shape = [])] y: &mut Array,
        ) {
            let tiles = x.tiles([2]).pad(-0.5);
            let left = tiles.load([positions.index(0, 0).load()]);
            let right = tiles.load([positions.index(0, 1).load()]);
            let product = (left as f32) * ((right as f32) + 1.0);
            let correction = ((left as f32) + (right as f32)) * 0.00390625;
            y.store((product + correction).sum([0]));
        }

        let [signed, unsigned] = [DataType::I32, DataType::U32].map(|data_type| ArrayType::new_static(data_type, [2]));
        let x = Array::vector(vec![0f32, -2., 3.]).unwrap();
        let half = x.converted_to(DataType::BF16).unwrap();
        for (input, definition) in [
            (&x, paired::definition::<f32, i32>(&x.r#type(), &signed).unwrap()),
            (&half, paired::definition::<bf16, u32>(&half.r#type(), &unsigned).unwrap()),
        ] {
            let index_type = definition.operation().parameters()[1].r#type().data_type();
            let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();

            // The first pair shares one tile. At `x[0] = 0`, two half-ULP corrections give the `BF16` gradient
            // `1 + 2⁻⁷` only if the sum rounds once. The remaining pairs cover partial and fully padded loads.
            for indices in [[0u32, 0], [0, 1], [1, 2]] {
                let [i, j] = indices.map(|index| 2 * index as usize);
                let (value, gradient) = differentiate_at(input.clone())
                    .value_and_gradient(|x| {
                        let x = x.convert_element_type(DataType::F32)?;
                        let fill = x.context().lift(Array::scalar(-0.5f32)?)?;
                        let padded = x.pad(&fill, &[0], &[3], &[0])?;
                        let left = padded.slice(&[i], &[i + 2], &[1])?;
                        let right = padded.slice(&[j], &[j + 2], &[1])?;
                        let one = right.fill_like(1f32)?;
                        let product = left.clone() * (right.clone() + one);
                        let scale = left.fill_like(0.00390625f32)?;
                        (product + (left + right) * scale).sum(&[0])
                    })
                    .unwrap();
                let positions = Array::vector(indices.to_vec()).unwrap().converted_to(index_type).unwrap();
                let mut inputs = vec![input.clone(), positions];
                assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![value]));
                inputs.push(Array::scalar(1f32).unwrap());
                assert_eq!(pullback.interpret(inputs, 1), Ok(vec![gradient]));
            }

            // Both signed indices must still be checked in order, even for masked loads.
            if index_type == DataType::I32 {
                for positions in [vec![-1i32, -2], vec![0, -2]] {
                    let mut inputs = vec![input.clone(), Array::vector(positions).unwrap()];
                    let error = definition.interpret(inputs.clone(), 1).unwrap_err();
                    inputs.push(Array::scalar(1f32).unwrap());
                    assert_eq!(pullback.interpret(inputs, 1), Err(error));
                }
            }
        }
    }

    #[test]
    fn test_verified_kernel_pullback_cumulative_operations() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn scanned(
            #[input(data_type = F32, rank = 2, block = [1, 3], index = [i, 0])] x: &Array,
            #[output(data_type = F32, shape = [2, 3], block = [1, 3], index = [i, 0])] products: &mut Array,
            #[output(data_type = F32, shape = [2, 3], block = [1, 3], index = [i, 0])] maxima: &mut Array,
        ) {
            let (product, maximum) = cumulative_rows(x.load());
            products.store(product);
            maxima.store(maximum);
        }

        let definition = scanned::definition(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap();
        let verified = definition.verify().unwrap();
        let [x, tangent, products, maxima, product_tangents, maximum_tangents] = [
            [2f32, 3., 4., 1., 5., 2.],
            [1., 10., 100., 1., 0., 2.],
            [2., 6., 24., 1., 5., 10.],
            [2., 3., 4., 1., 5., 5.],
            [1., 23., 692., 1., 5., 20.],
            [1., 10., 100., 1., 0., 0.],
        ]
        .map(|values| Array::matrix(2, 3, values.to_vec()).unwrap());
        assert_eq!(
            verified.jvp(&[0]).unwrap().interpret(vec![x.clone(), tangent], 2),
            Ok(vec![products, maxima, product_tangents, maximum_tangents]),
        );

        // The first cotangent gives `[[1231, 820, 600], [16, 3, 5]]` and the second one gives the rest.
        let [product_cotangents, maximum_cotangents, expected] =
            [[1f32, 10., 100., 1., 1., 1.], [1., 10., 100., 1., 10., 100.], [1232., 830., 700., 17., 113., 5.]]
                .map(|values| Array::matrix(2, 3, values.to_vec()).unwrap());
        let pullback = verified.pullback(&[0], &[0, 1]).unwrap();
        assert_eq!(pullback.interpret(vec![x, product_cotangents, maximum_cotangents], 2), Ok(vec![expected]));
    }

    #[test]
    fn test_verified_kernel_pullback_empty_arrays() {
        // The body stores nothing because its output has no elements.
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let definition = KernelDefinition::<NoKernelExtension>::trace(copy_call(empty), |_| Ok(())).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let empty = Array::vector(Vec::<f32>::new()).unwrap();
        assert_eq!(pullback.interpret(vec![empty.clone(), empty.clone()], 1), Ok(vec![empty]));
    }

    #[test]
    fn test_verified_kernel_pullback_slices() {
        #[kernel(crate = "crate")]
        fn scaled(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] table: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] y: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] power: &mut Array,
        ) {
            y.store(x.load() * table.slice([4..6]).load());
            let mut value = x.load();
            for step in 0..2 {
                value = value * table.slice([2..4]).load();
            }
            power.store(value);
        }

        // The table is not differentiated, so the pullback of `y` loads the same two elements of it as the original
        // kernel. The loop would load the whole table, but only the other output needs it.
        let definition = scaled::definition(
            &ArrayType::new_static(DataType::F32, [2]),
            &ArrayType::new_static(DataType::F32, [1024]),
        )
        .unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0], &[0]).unwrap();
        let [pullback] = transpose.definitions() else { panic!("expected a single kernel") };
        assert_eq!(
            pullback.body().to_string(),
            indoc! {"
                lambda %0:ref<f32[2]>, %1:ref<f32[1024]>, %2:ref<f32[2]>, %3:ref<f32[2]> .
                let %4:f32[2] = reference_read %2
                    %5:f32[2] = reference_read [transforms=[slice(axes=[4:6])]] %1
                    %6:f32[2] = mul %5 %4
                    () = reference_write %3 %6
                in ()"},
        );
    }

    #[test]
    fn test_verified_kernel_pullback_with_saved_outputs() {
        #[kernel(crate = "crate")]
        fn normalized(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] result: &mut Array,
            #[output(data_type = F32, shape = [])] total: &mut Array,
            #[output(data_type = F32, shape = [])] normalizer: &mut Array,
        ) {
            let value = x.load();
            let mut numerator = 0.0f32;
            let mut denominator = 1.0f32;
            for step in 0..3 {
                numerator += value * value;
                denominator += value;
            }
            result.store(numerator / denominator);
            total.store(numerator);
            normalizer.store(denominator);
        }

        let definition = normalized::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let verified = definition.verify().unwrap();
        let x = Array::scalar(1f32).unwrap();
        let outputs = definition.interpret(vec![x.clone()], 1).unwrap();
        let result = Array::scalar(16f32).unwrap();
        let normalizer = Array::scalar(1f32).unwrap();

        // At x = 1 the derivative of 3x² / (1 + 3x) is 15/16. The saved denominator also receives its own
        // cotangent, so the input cotangent is 16 * 15/16 + 1 * 3.
        let expected = vec![Array::scalar(18f32).unwrap()];
        let ordinary = verified.pullback(&[0], &[0, 2]).unwrap();
        let saved = verified.pullback_with_saved_outputs(&[0], &[0, 2], &[2, 1]).unwrap();
        let inputs = vec![x.clone(), result.clone(), normalizer.clone()];
        assert_eq!(ordinary.interpret(inputs, 1), Ok(expected.clone()));
        let inputs = vec![x, outputs[2].clone(), outputs[1].clone(), result, normalizer];
        assert_eq!(saved.interpret(inputs, 1), Ok(expected));

        for (pullback, count) in [(ordinary, 2), (saved, 1)] {
            let [kernel] = pullback.definitions() else { panic!("expected a single kernel") };
            let loops = kernel.body().instructions().iter().filter(|instruction| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            });
            assert_eq!(loops.count(), count, "{}", kernel.body());
        }
    }

    #[test]
    fn test_verified_kernel_pullback_with_saved_outputs_invalid() {
        #[kernel(crate = "crate", grid(i = sequential(2)))]
        fn accumulated(
            #[input(data_type = F32, rank = 1, block = [2], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [2])] total: &mut Array,
            #[output(data_type = F32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
        ) {
            let value = x.load();
            if i == 0 {
                total.store(zeros::<f32>([2]));
            }
            total.accumulate(value);
            y.store_where(value, y.window_mask());
        }

        let definition = accumulated::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let verified = definition.verify().unwrap();
        assert_eq!(
            verified.pullback_with_saved_outputs(&[0], &[0], &[2]).unwrap_err(),
            KernelTransformError::Unsupported {
                message: "invalid or repeated kernel differentiation saved output 2".to_owned(),
            },
        );

        // The final arrays contain neither the first step's contribution to the total nor the masked element.
        for index in [0, 1] {
            assert_eq!(
                verified.pullback_with_saved_outputs(&[0], &[0], &[index]).unwrap_err(),
                KernelTransformError::Unsupported {
                    message: format!(
                        "saving kernel output {index} requires an in-bounds window that no other grid point updates"
                    ),
                },
            );
        }
    }

    /// Returns a kernel that computes the square of each element.
    fn square_definition(size: usize) -> KernelDefinition {
        #[kernel(crate = "crate", grid(i = x.shape()[0]))]
        fn square(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.load() * x.load());
        }

        square::definition(&ArrayType::new_static(DataType::F32, [size])).unwrap()
    }

    /// Calls the kernel of [`square_definition`] for a vector of three elements.
    fn square<V: Value<Type = ArrayIrType, Domain: KernelCallContext>>(x: &V) -> Result<V, ProgramError> {
        Ok(x.domain().call_kernel(&square_definition(3), std::slice::from_ref(x))?.remove(0))
    }

    /// Traces `function` for `inputs` in a program that can call kernels on the host.
    fn trace_with_kernels(
        inputs: &[Array],
        function: impl FnOnce(Vec<TestTracer>) -> Result<Vec<TestTracer>, ProgramError>,
    ) -> Result<FlatProgram<TestContext>, ProgramError> {
        let types = inputs.iter().map(|input| ArrayIrType::Array(input.r#type().into_owned())).collect::<Vec<_>>();
        TestContext::trace(function, types).map(|(_, program)| program)
    }

    /// Runs `program` on the host.
    fn interpret(program: &FlatProgram<TestContext>, inputs: &[Array]) -> Vec<Array> {
        let outputs = program.interpret(inputs.iter().cloned().map(TestValue::Array).collect()).unwrap();
        outputs
            .into_iter()
            .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
            .collect()
    }

    #[test]
    fn test_kernel_operation_jvp() {
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();
        let tangent = Array::vector(vec![1f32, 10., 100.]).unwrap();
        let program = trace_with_kernels(std::slice::from_ref(&x), |inputs| {
            Ok(vec![TestTracer::from_projected(
                square(&inputs[0])?.into_projected()?.reduce(&[0], ReductionKind::Sum)?,
            )])
        })
        .unwrap();
        let jvp = program.jvp().unwrap();
        let expected = vec![Array::scalar(14f32).unwrap(), Array::scalar(642f32).unwrap()];
        assert_eq!(interpret(&jvp, &[x, tangent]), expected);

        // One kernel call computes the outputs together with their tangents.
        let names = |program: &FlatProgram<TestContext>| {
            let instructions = program.entry_region_ref().instructions();
            instructions.iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>()
        };
        assert_eq!(names(&program), [KERNEL_CALL_OPERATION_NAME, "reduce"]);
        assert_eq!(names(&jvp), [KERNEL_CALL_OPERATION_NAME, "reduce", "reduce"]);
    }

    #[test]
    fn test_kernel_operation_jvp_for_transpose() {
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();

        // Ryft derives the gradient of the kernel from its body.
        let program = trace_with_kernels(std::slice::from_ref(&x), |mut inputs| {
            let gradient = differentiate_at(inputs.remove(0)).gradient(|x| {
                let sum = square(&x)?.into_projected()?.reduce(&[0], ReductionKind::Sum)?;
                Ok::<_, ProgramError>(ValueProjection::<ArrayType>::from_projected(sum.exp()?))
            })?;
            Ok(vec![gradient])
        })
        .unwrap();
        let scale = 2. * 14f32.exp();
        assert_eq!(interpret(&program, &[x]), vec![Array::vector(vec![scale, scale * 2., scale * 3.]).unwrap()]);
    }

    #[test]
    fn test_kernel_operation_jvp_for_transpose_composite() {
        let x = Array::vector(vec![1f32, 2., 3.]).unwrap();
        let program = trace_with_kernels(std::slice::from_ref(&x), |mut inputs| {
            let gradient = differentiate_at(inputs.remove(0)).gradient(|x| {
                let squares = composite(|x: TestTracer| square(&x))
                    .with_vjp(
                        |x: TestTracer| Ok((square(&x)?, x)),
                        // The actual gradient is two times `x`. The rule returns its square instead, which shows that
                        // Ryft uses the rule.
                        |x: TestTracer, cotangent: TestTracer| {
                            let square = ValueProjection::<ArrayType>::into_projected(square(&x)?)?;
                            let gradient = square * cotangent.into_projected()?;
                            Ok(TestTracer::from_projected(gradient))
                        },
                    )
                    .call(x)?;
                let sum = squares.into_projected()?.reduce(&[0], ReductionKind::Sum)?;
                Ok::<_, ProgramError>(ValueProjection::<ArrayType>::from_projected(sum))
            })?;
            Ok(vec![gradient])
        })
        .unwrap();
        assert_eq!(interpret(&program, &[x]), vec![Array::vector(vec![1f32, 4., 9.]).unwrap()]);
    }
}
