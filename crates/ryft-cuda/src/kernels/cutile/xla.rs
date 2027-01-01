//! XLA custom calls for cuTile [`CompiledKernel`] output through the shared CUDA artifact handler.
//!
//! The cuTile compiler in [`crate::kernels::cutile`] owns compilation, its manifest, and physical argument expansion.
//! [`CuTileCustomCallAdapter`] validates logical array types and kernel identity against the [`VerifiedKernel`]
//! boundary and delegates custom call construction and payload persistence to [`CudaKernelCustomCallAdapter`].
//! A [`KernelCompilerBinding`](ryft_xla::KernelCompilerBinding) checks the [`Target`] against live
//! [`KernelExecutionFacts`], requiring an exact compute capability match on every device. The binding
//! supplies a private CUDA launcher for locally compiled kernels. When embedding an artifact directly,
//! use [`KernelTarget::admit_execution`] to check those facts before execution. The
//! [`CudaKernelLauncher`](crate::CudaKernelLauncher) used by [`runtime_provider`]
//! accepts ordinary cubins on the same major revision with an equal or newer minor revision.
//!
//! Direct manifest restoration via [`CompiledKernel::from_manifest`] validates the recorded compiler configuration and
//! lowers the [`VerifiedKernel`] again to verify that the emitted Tile IR or PTX matches the recorded source digest.
//! Before loading the native executable, [`Session::load_kernel`](ryft_xla::Session::load_kernel) checks the compiler
//! and adapter configuration against the [`ryft_xla::CompiledKernel`]. Neither route requires the compiler to run.

use std::any::TypeId;
use std::borrow::Cow;

use ryft_core::{CustomCallOperation, EffectClass, Typed};
use ryft_kernels::{NoKernelExtension, VerifiedKernel};
use ryft_pjrt::{VERSION, Value};
use ryft_xla::{KernelCallError, KernelCustomCallAdapter, KernelExecutionFacts, KernelRuntime, KernelTarget};

use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::{COMPILER_SCHEMA_VERSION, CompiledKernel, Compiler, Target, TileIntrinsic};
use crate::xla::pjrt::parse_cuda_version;
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter, runtime_provider};

/// Adapts a validated cuTile [`CompiledKernel`] into a [`CustomCallOperation`] via [`CudaKernelCustomCallAdapter`]
/// targeting [`CUDA_KERNEL_CUSTOM_CALL_TARGET`], which launches through the session's
/// [`CudaKernelLauncher`](crate::CudaKernelLauncher). The cuTile compiler binding supplies
/// the runtime for locally compiled portable kernels and [`TileIntrinsic`] kernels.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CuTileCustomCallAdapter;

impl<E: CuTileExtension> KernelCustomCallAdapter<CompiledKernel, E> for CuTileCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(format!(
            "cuTile embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; cutile_python_v2; \
             CUDA envelope {} with {}; static i32 shapes and strides",
            CudaKernelCustomCallAdapter::ENVELOPE_VERSION,
            CudaKernelCustomCallAdapter::PAYLOAD_SCHEMA,
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        let types = logical.parameters().iter().map(|parameter| parameter.r#type());
        if types.ne(output.parameter_types().iter().map(Cow::Borrowed)) {
            return Err(KernelCallError::Invalid {
                message: "cuTile parameter types differ from the logical kernel boundary".to_owned(),
            });
        }

        if output.semantic_key() != kernel.definition().semantic_key()? {
            return Err(KernelCallError::Invalid {
                message: "cuTile artifact belongs to a different kernel definition".to_owned(),
            });
        }

        // Preserve the XLA assertion token chain of the verified program even when lowering proves a scalar index valid
        // or clamps it to its declared range.
        let assertions = kernel.effects().classes().contains(EffectClass::OrderedAssertion);
        CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true)
            .with_assertions(assertions)
            .custom_call(kernel, output.artifact())
    }

    #[inline]
    fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_, E>, call: &CustomCallOperation) -> bool {
        call.target_name() == CUDA_KERNEL_CUSTOM_CALL_TARGET
            && CudaKernelCustomCallAdapter::from_custom_call(kernel, call).is_ok()
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        if !facts.platform_name().eq_ignore_ascii_case("cuda") || parse_cuda_version(facts.platform_version()).is_err()
        {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires a CUDA 12.0 or newer PJRT platform".to_owned(),
            });
        }

        if !facts.has_ffi_extension()
            || facts.pjrt_version().major != VERSION.major
            || facts.pjrt_version().minor < VERSION.minor
        {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires a compatible PJRT FFI extension".to_owned(),
            });
        }

        if facts.devices().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "cuTile execution requires at least one CUDA device".to_owned(),
            });
        }

        let (major, minor) = self.compute_capability();
        let capability = Value::String(format!("{major}.{minor}"));
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&capability) {
                return Err(KernelCallError::Invalid {
                    message: format!("cuTile requires exact device compute capability `{major}.{minor}`"),
                });
            }
        }

        Ok(())
    }

    fn runtime(&self, extension: TypeId) -> Option<KernelRuntime> {
        if extension != TypeId::of::<NoKernelExtension>() && extension != TypeId::of::<TileIntrinsic>() {
            return None;
        }

        // SAFETY: The cuTile compiler owns the image and physical parameter expansion. Native overrides require
        // a trusted PTX binding. XLA keeps this provider private to locally selected calls, excludes graph capture
        // and retains the launch resources through device completion.
        Some(unsafe { KernelRuntime::new::<Compiler, CuTileCustomCallAdapter>(runtime_provider()) })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, Array, ArrayIrOperation, ArrayOperation, ArrayType, CompareOperation, ComparisonDirection,
        ConstantOperation, Context, ConvertElementTypeOperation, CustomCallInputOutputAlias, DataType, DimensionBounds,
        DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType, DimensionVariable, DotOperation,
        EffectClass, LogisticOperation, MaxOperation, MinOperation, NotOperation, PowOperation, ReduceOperation,
        ReductionKind, ReferenceRead, ReferenceWrite, bf16, f8e4m3fn, f8e5m2, f16,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelDefinition, KernelParameter,
        KernelParameterAccess, KernelSchedule, MappingExpression, MaskedLoadOperation, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_pjrt::Version;
    use ryft_xla::{KernelCustomCall, KernelDeviceFacts, RUNTIME_REQUIREMENTS_ATTRIBUTE};

    use crate::kernels::cutile::Options;
    use crate::kernels::cutile::tests::{
        cache_update, fixture_output, fixture_output_for, fixture_output_with_options, intrinsic_product,
        partial_matmul, private_copy, selected_rows, split_copy,
    };
    use crate::launches::tests::split_sum;
    use crate::xla::tests::embedded_artifact;

    use super::*;

    /// Returns device facts reporting `capability` under the `compute_capability` PJRT device attribute.
    fn device(capability: &str) -> KernelDeviceFacts {
        KernelDeviceFacts::new(
            "GPU",
            BTreeMap::from([("compute_capability".to_owned(), Value::String(capability.to_owned()))]),
        )
    }

    /// Returns execution facts for `platform_version` and `devices` without opening a native PJRT client.
    fn facts_with(platform_version: &str, devices: Vec<KernelDeviceFacts>) -> KernelExecutionFacts {
        KernelExecutionFacts::new("CUDA", platform_version, VERSION, true, BTreeMap::new(), devices)
    }

    /// Kernel with inputs and an independently computed output.
    struct Case {
        /// Name to report when the case fails.
        name: &'static str,

        /// Kernel to run.
        definition: KernelDefinition,

        /// Input arrays in declaration order.
        inputs: Vec<Array>,

        /// Expected value of the only output.
        expected: Array,

        /// How closely the output of a device must match `expected`.
        comparison: Comparison,
    }

    impl Case {
        /// Checks an output that was computed on a device if `device` is `true` and by the host interpreter otherwise.
        fn check(&self, output: &Array, device: bool) {
            let name = self.name;
            assert_eq!(output.r#type(), self.expected.r#type(), "{name}");
            match self.comparison {
                Comparison::DefaultDot if device => {
                    for (output, expected) in
                        output.elements::<f32>().unwrap().iter().zip(self.expected.elements::<f32>().unwrap())
                    {
                        assert!(*output == expected || *output == 1.0, "{name}: {output} differs from {expected}");
                    }
                }
                Comparison::AnyNan => {
                    for (output, expected) in
                        output.elements::<f32>().unwrap().iter().zip(self.expected.elements::<f32>().unwrap())
                    {
                        assert!(
                            output.to_bits() == expected.to_bits() || output.is_nan() && expected.is_nan(),
                            "{name}: {output} differs from {expected}",
                        );
                    }
                }
                _ => assert_eq!(output.logical_bytes(), self.expected.logical_bytes(), "{name}"),
            }
        }
    }

    /// How closely the output of a device must match the expected output of a [`Case`].
    #[derive(Copy, Clone)]
    enum Comparison {
        /// Every bit must match, including the payloads of NaNs and the signs of zeros.
        ExactBits,

        /// Any NaN matches an expected NaN. All other elements must match exactly.
        AnyNan,

        /// Every element is one product of 1 + 2⁻¹² and 1 + 2⁻¹³. Devices can return that product or round both factors
        /// to one in TF32. The host interpreter must return the exact product.
        DefaultDot,
    }

    /// Adds independently loaded tiles, including a partially populated final output tile.
    #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
    fn vector_add(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
    ) {
        let [block] = output.tile_index();
        let left_tiles = left.tiles([256]).pad(0.0);
        let right_tiles = right.tiles([256]).pad(0.0);
        output.store(left_tiles.load([block]) + right_tiles.load([block]));
    }

    /// Multiplies two matrices whose extents are multiples of 32 on a grid of blocks. The program `(i, j, k)` adds the
    /// product of the input blocks `(i, k)` and `(k, j)` into the output block `(i, j)`, which it zeroes at the first step
    /// of the sequential axis `k`, so each output block is initialized once and then accumulates the whole contraction.
    #[kernel(
        crate = "ryft_kernels",
        grid(
            i = left.shape()[0].div_ceil(32),
            j = right.shape()[1].div_ceil(32),
            k = sequential(left.shape()[1].div_ceil(32)),
        ),
        requires = left.shape()[1] == right.shape()[0],
    )]
    fn blocked_matmul(
        #[input(data_type = F32, rank = 2, block = [32, 32], index = [i, k])] left: &Array,
        #[input(data_type = F32, rank = 2, block = [32, 32], index = [k, j])] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [32, 32], index = [i, j])]
        output: &mut Array,
    ) {
        if k == 0 {
            output.store(zeros::<f32>([32, 32]));
        }
        output.accumulate(left.load().dot(right.load()));
    }

    /// Multiplies two matrices of any shape like [`blocked_matmul`]. The edge blocks are masked, so their padding is
    /// loaded as zero, contributes nothing to the products, and is never stored.
    #[kernel(
        crate = "ryft_kernels",
        grid(
            i = left.shape()[0].div_ceil(32),
            j = right.shape()[1].div_ceil(32),
            k = sequential(left.shape()[1].div_ceil(32)),
        ),
        requires = left.shape()[1] == right.shape()[0],
    )]
    fn masked_blocked_matmul(
        #[input(data_type = F32, rank = 2, block = [32, 32], index = [i, k], boundary = masked)] left: &Array,
        #[input(data_type = F32, rank = 2, block = [32, 32], index = [k, j], boundary = masked)] right: &Array,
        #[output(
            data_type = F32,
            shape = [left.shape()[0], right.shape()[1]],
            block = [32, 32],
            index = [i, j],
            boundary = masked,
        )]
        output: &mut Array,
    ) {
        if k == 0 {
            output.store(zeros::<f32>([32, 32]));
        }
        output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
    }

    /// Sums a vector whose length is a multiple of 128 into `total` on a parallel grid. Every program reduces its own
    /// block and adds the partial sum to `total` atomically, so the programs need no ordering.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0].div_ceil(128)))]
    fn parallel_sum(
        #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
        #[inout(data_type = F32, rank = 0)] total: &mut Array,
    ) {
        total.atomic_accumulate(input.load().reduce_sum([0]));
    }

    /// Constructs two ordered updates to one read-write root, retaining the declared input/output alias.
    fn alias_case() -> Case {
        let r#type = ArrayType::new_static(DataType::F32, [67]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let ones = Array::from_elements(r#type.clone(), &[1.0f32; 67]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let one = context.bind(ArrayOperation::Constant(ConstantOperation::new(ones)), vec![], &[])?.remove(0);
            let first = context
                .bind(ArrayOperation::Add(AddOperation::new()), vec![], &[references[0].read()?, one.clone()])?
                .remove(0);
            references[0].write(&first)?;
            let second = context
                .bind(ArrayOperation::Add(AddOperation::new()), vec![], &[references[0].read()?, one])?
                .remove(0);
            references[0].write(&second)
        })
        .unwrap();
        let values = (0..67).map(|index| index as f32 - 20.0).collect::<Vec<_>>();
        let expected = values.iter().map(|value| value + 2.0).collect::<Vec<_>>();
        Case {
            name: "alias",
            definition,
            inputs: vec![Array::vector(values).unwrap()],
            expected: Array::vector(expected).unwrap(),
            comparison: Comparison::ExactBits,
        }
    }

    /// Creates kernels with partial tiles, batching, aliases, private storage and the default product precision.
    fn tile_cases() -> Vec<Case> {
        let exact = |name, definition, inputs, expected| Case {
            name,
            definition,
            inputs,
            expected,
            comparison: Comparison::ExactBits,
        };

        // The extents surround the warp and tile boundaries.
        let mut cases = [1, 31, 32, 33, 255, 256, 257, 1003]
            .into_iter()
            .map(|extent| {
                let left = (0..extent).map(|index| ((index * 17) % 37) as f32 - 18.0).collect::<Vec<_>>();
                let right = (0..extent).map(|index| ((index * 13 + 5) % 29) as f32 - 14.0).collect::<Vec<_>>();
                let sum = left.iter().zip(&right).map(|(left, right)| left + right).collect::<Vec<_>>();
                let r#type = ArrayType::new_static(DataType::F32, [extent]);
                exact(
                    "vector_add",
                    vector_add::definition(&r#type, &r#type).unwrap(),
                    vec![Array::vector(left).unwrap(), Array::vector(right).unwrap()],
                    Array::vector(sum).unwrap(),
                )
            })
            .collect::<Vec<_>>();

        // Batching adds a leading axis to every parameter.
        let r#type = ArrayType::new_static(DataType::F32, [1003]);
        let definition = vector_add::definition(&r#type, &r#type).unwrap();
        let left = (0..2 * 1003).map(|index| index as f32).collect::<Vec<_>>();
        let right = (0..2 * 1003).map(|index| (index % 7) as f32 - 3.0).collect::<Vec<_>>();
        let sum = left.iter().zip(&right).map(|(left, right)| left + right).collect::<Vec<_>>();
        cases.push(exact(
            "batched_vector_add",
            definition.batched(2, &[Some(0), Some(0), Some(0)], 1024).unwrap(),
            vec![Array::matrix(2, 1003, left).unwrap(), Array::matrix(2, 1003, right).unwrap()],
            Array::matrix(2, 1003, sum).unwrap(),
        ));

        // Each of the three entries in the last contraction tile contributes a distinct weight.
        let left = (0..33 * 35).map(|index| (1 + index / 35) as f32).collect::<Vec<_>>();
        let right = (0..35 * 34)
            .map(|index| (index % 34 + 1) as f32 * if index / 34 < 32 { 1.0 } else { (index / 34 - 30) as f32 })
            .collect::<Vec<_>>();
        let product = (0..33 * 34).map(|index| (41 * (index / 34 + 1) * (index % 34 + 1)) as f32).collect();
        let inputs = vec![Array::matrix(33, 35, left).unwrap(), Array::matrix(35, 34, right).unwrap()];
        let product = Array::matrix(33, 34, product).unwrap();
        let masked = masked_blocked_matmul::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
        cases.push(exact("partial_matmul", partial_matmul(), inputs.clone(), product.clone()));
        cases.push(exact("masked_blocked_matmul", masked, inputs, product));

        let copied = Array::vector((0..67).map(|index| index as f32 - 20.0).collect::<Vec<_>>()).unwrap();
        cases.push(exact("private_copy", private_copy(), vec![copied.clone()], copied));
        cases.push(alias_case());
        cases
    }

    /// Builds one whole-array operation and supplies independently chosen expected elements.
    fn operation_case(
        name: &'static str,
        operation: ArrayOperation<Array>,
        inputs: Vec<Array>,
        expected: Array,
    ) -> Case {
        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        parameters.push(
            KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
        );
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let (output, inputs) = references.split_last().unwrap();
            let operands = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
            let result = output.context().bind(operation, vec![], &operands)?.remove(0);
            output.write(&result)
        })
        .unwrap();
        Case { name, definition, inputs, expected, comparison: Comparison::ExactBits }
    }

    /// A U32 scalar covers the entire accepted domain without a dynamic assertion. Preserve its high bit.
    fn dimension_case() -> Case {
        let input = Array::scalar(u32::MAX).unwrap();
        let expected = Array::scalar(i64::from(u32::MAX)).unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", DimensionBounds::unbounded()));
            let value = context
                .bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[references[0].read()?])?
                .remove(0);
            let result = context
                .bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &[value])?
                .remove(0);
            references[1].write(&result)
        })
        .unwrap();
        Case { name: "u32_dimension", definition, inputs: vec![input], expected, comparison: Comparison::ExactBits }
    }

    /// Copies two distinct elements on the sequential axis; the i64 coordinate indexes both windows.
    fn sequential_copy_case() -> Case {
        let input = Array::vector(vec![3i32, 7]).unwrap();
        let r#type = input.r#type().into_owned();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (r#type, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let definition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        Case {
            name: "sequential_copy",
            definition,
            inputs: vec![input.clone()],
            expected: input,
            comparison: Comparison::ExactBits,
        }
    }

    /// Fills two masked elements with distinct runtime values that a second input supplies.
    fn tile_padding_case() -> Case {
        let input = Array::vector(vec![10i32, 20, 30, 40]).unwrap();
        let fill = Array::vector(vec![-1i32, -2, -3, -4]).unwrap();
        let mask = Array::vector(vec![true, false, true, false]).unwrap();
        let expected = Array::vector(vec![10i32, -2, 30, -4]).unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(fill.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(mask.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let operands = [references[0].clone(), references[2].read()?, references[1].read()?];
            let value = references[0].context().bind(MaskedLoadOperation::new(), vec![], &operands)?.remove(0);
            references[3].write(&value)
        })
        .unwrap();
        Case {
            name: "non_uniform_gather_padding",
            definition,
            inputs: vec![input, fill, mask],
            expected,
            comparison: Comparison::ExactBits,
        }
    }

    /// Exercises the numerical edge cases that select different cuTile operations, types, and NaN rules.
    fn typed_cases() -> Vec<Case> {
        let lhs_nan = f32::from_bits(0xffc0_1234);
        let rhs_nan = f32::from_bits(0x7fc0_5678);
        let extrema = vec![
            Array::vector(vec![lhs_nan, 1.0, lhs_nan, -0.0, 0.0]).unwrap(),
            Array::vector(vec![1.0, rhs_nan, rhs_nan, 0.0, -0.0]).unwrap(),
        ];
        let promoted =
            vec![Array::vector(vec![-1i32, i32::MAX]).unwrap(), Array::vector(vec![2u32, u32::MAX]).unwrap()];
        let mut cases = vec![
            dimension_case(),
            sequential_copy_case(),
            tile_padding_case(),
            operation_case(
                "mixed_i32_u32",
                ArrayOperation::Add(AddOperation::new()),
                promoted.clone(),
                Array::vector(vec![1i64, 6442450942]).unwrap(),
            ),
            operation_case(
                "mixed_i32_u32_compare",
                ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                promoted,
                Array::vector(vec![true, true]).unwrap(),
            ),
            operation_case(
                "mixed_i64_u64",
                ArrayOperation::Add(AddOperation::new()),
                vec![Array::scalar(-2i64).unwrap(), Array::scalar(3u64).unwrap()],
                Array::scalar(1f64).unwrap(),
            ),
            operation_case(
                "mixed_i64_f16",
                ArrayOperation::Add(AddOperation::new()),
                vec![Array::scalar(-2i64).unwrap(), Array::scalar(f16::from_f32(2.5)).unwrap()],
                Array::scalar(f16::from_f32(0.5)).unwrap(),
            ),
            operation_case(
                "minimum",
                ArrayOperation::Min(MinOperation::new()),
                extrema.clone(),
                Array::vector(vec![lhs_nan, rhs_nan, lhs_nan, -0.0, -0.0]).unwrap(),
            ),
            operation_case(
                "maximum",
                ArrayOperation::Max(MaxOperation::new()),
                extrema,
                Array::vector(vec![lhs_nan, rhs_nan, lhs_nan, 0.0, 0.0]).unwrap(),
            ),
            operation_case(
                "float_boolean",
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                vec![Array::vector(vec![lhs_nan, f32::NEG_INFINITY, f32::INFINITY, -0.25, -0.0, 0.0]).unwrap()],
                Array::vector(vec![true, true, true, true, false, false]).unwrap(),
            ),
            operation_case(
                "integer_boolean",
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                vec![Array::vector(vec![0i32, 1, 2, -2, i32::MIN, i32::MAX]).unwrap()],
                Array::vector(vec![false, true, true, true, true, true]).unwrap(),
            ),
            operation_case(
                "f16_sum",
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                vec![Array::vector([2048.0, 1.0, -2048.0].map(f16::from_f32).to_vec()).unwrap()],
                Array::scalar(f16::from_f32(1.0)).unwrap(),
            ),
            operation_case(
                "bf16_sum",
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                vec![Array::vector([256.0, 1.0, -256.0].map(bf16::from_f32).to_vec()).unwrap()],
                Array::scalar(bf16::from_f32(1.0)).unwrap(),
            ),
            operation_case(
                "f16_dot",
                ArrayOperation::Dot(DotOperation::matmul()),
                vec![
                    Array::from_elements(ArrayType::new_static(DataType::F16, [1, 2]), &[f16::from_f32(256.0); 2])
                        .unwrap(),
                    Array::from_elements(
                        ArrayType::new_static(DataType::F16, [2, 1]),
                        &[256.0, -256.0].map(f16::from_f32),
                    )
                    .unwrap(),
                ],
                Array::from_elements(ArrayType::new_static(DataType::F16, [1, 1]), &[f16::from_f32(0.0)]).unwrap(),
            ),
        ];
        for (name, kind, zero) in
            [("minimum_over_axis", ReductionKind::Min, -0f32), ("maximum_over_axis", ReductionKind::Max, 0f32)]
        {
            let input = Array::from_elements(
                ArrayType::new_static(DataType::F32, [2, 3]),
                &[lhs_nan, rhs_nan, 1.0, -0.0, 0.0, -0.0],
            )
            .unwrap();
            let mut case = operation_case(
                name,
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], kind)),
                vec![input],
                Array::vector(vec![f32::NAN, zero]).unwrap(),
            );
            case.comparison = Comparison::AnyNan;
            cases.push(case);
        }
        for (name, operation, expected) in [
            ("boolean_minimum", ArrayOperation::Min(MinOperation::new()), vec![false, false, false, true]),
            ("boolean_maximum", ArrayOperation::Max(MaxOperation::new()), vec![false, true, true, true]),
        ] {
            let lhs = Array::vector(vec![false, false, true, true]).unwrap();
            let rhs = Array::vector(vec![false, true, false, true]).unwrap();
            cases.push(operation_case(name, operation, vec![lhs, rhs], Array::vector(expected).unwrap()));
        }
        for (name, size) in [("scalar_tile_dot_precision", 1), ("matrix_tile_dot_precision", 32)] {
            let r#type = ArrayType::new_static(DataType::F32, [size, size]);
            let mut left = vec![0f32; size * size];
            let mut right = vec![0f32; size * size];
            let lhs = 1.0f32 + 1.0 / 4096.0;
            let rhs = 1.0f32 + 1.0 / 8192.0;
            for index in 0..size {
                left[index * size] = lhs;
                right[index] = rhs;
            }
            let expected = Array::from_elements(r#type.clone(), &vec![lhs * rhs; size * size]).unwrap();
            let inputs = vec![
                Array::from_elements(r#type.clone(), &left).unwrap(),
                Array::from_elements(r#type, &right).unwrap(),
            ];
            let mut case = operation_case(name, ArrayOperation::Dot(DotOperation::matmul()), inputs, expected);
            case.comparison = Comparison::DefaultDot;
            cases.push(case);
        }
        let identity = Array::vector(vec![f16::from_bits(0xfe42), f16::NEG_ZERO]).unwrap();
        cases.push(operation_case(
            "minimum_no_axes",
            ArrayOperation::Reduce(ReduceOperation::new(vec![], ReductionKind::Min)),
            vec![identity.clone()],
            identity,
        ));

        // Each row ends with one live column in its third block. Distinct values expose skipped or repeated columns.
        let elements = 0i64..2 * 2049;
        cases.push(operation_case(
            "padded_complement_i64",
            ArrayOperation::Not(NotOperation::new()),
            vec![Array::matrix(2, 2049, elements.clone().collect()).unwrap()],
            Array::matrix(2, 2049, elements.map(|value| !value).collect()).unwrap(),
        ));

        let left = Array::from_elements(ArrayType::new_static(DataType::F32, [32, 64]), &[1f32; 32 * 64]).unwrap();
        let right = Array::from_elements(ArrayType::new_static(DataType::F32, [64, 32]), &[2f32; 64 * 32]).unwrap();
        let definition = blocked_matmul::definition(&left.r#type(), &right.r#type()).unwrap();
        cases.push(Case {
            name: "blocked_matmul",
            definition,
            inputs: vec![left, right],
            expected: Array::from_elements(ArrayType::new_static(DataType::F32, [32, 32]), &[128f32; 32 * 32]).unwrap(),
            comparison: Comparison::ExactBits,
        });

        // Pair each input with its signed and unsigned results. The largest in-range f64 values lie 1024 and
        // 2048 below the respective exclusive upper bounds because neither integer maximum is representable.
        let signed_limit = 2f64.powi(63);
        let unsigned_limit = 2f64.powi(64);
        let conversions = [
            (f64::NAN, 0, 0),
            (-f64::NAN, 0, 0),
            (f64::NEG_INFINITY, i64::MIN, 0),
            ((-signed_limit).next_down(), i64::MIN, 0),
            (-signed_limit, i64::MIN, 0),
            ((-signed_limit).next_up(), i64::MIN + 1024, 0),
            (-1.75, -1, 0),
            (0f64.next_down(), 0, 0),
            (-0.0, 0, 0),
            (0.0, 0, 0),
            (0f64.next_up(), 0, 0),
            (1.75, 1, 1),
            (signed_limit.next_down(), i64::MAX - 1023, (1u64 << 63) - 1024),
            (signed_limit, i64::MAX, 1u64 << 63),
            (signed_limit.next_up(), i64::MAX, (1u64 << 63) + 2048),
            (unsigned_limit.next_down(), i64::MAX, u64::MAX - 2047),
            (unsigned_limit, i64::MAX, u64::MAX),
            (unsigned_limit.next_up(), i64::MAX, u64::MAX),
            (f64::INFINITY, i64::MAX, u64::MAX),
        ];
        let input = Array::vector(conversions.iter().map(|&(value, _, _)| value).collect()).unwrap();
        cases.push(operation_case(
            "f64_to_i64_saturation",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I64, false)),
            vec![input.clone()],
            Array::vector(conversions.iter().map(|&(_, signed, _)| signed).collect()).unwrap(),
        ));
        cases.push(operation_case(
            "f64_to_u64_saturation",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U64, false)),
            vec![input],
            Array::vector(conversions.iter().map(|&(_, _, unsigned)| unsigned).collect()).unwrap(),
        ));

        let fp8_e4m3_inputs = vec![
            0.0f32,
            -0.0,
            448.0,
            464.0,
            -464.0,
            465.0,
            -465.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            1.5,
        ];
        let fp8_e4m3_expected =
            fp8_e4m3_inputs.iter().map(|&value| f8e4m3fn::from_f32(value).unwrap()).collect::<Vec<_>>();
        cases.push(operation_case(
            "f32_to_f8e4m3fn_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
            vec![Array::vector(fp8_e4m3_inputs).unwrap()],
            Array::vector(fp8_e4m3_expected).unwrap(),
        ));
        let fp8_e5m2_inputs = vec![
            0.0f32,
            -0.0,
            57344.0,
            61439.0,
            61440.0,
            -61440.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            1.5,
            -2.5,
        ];
        let fp8_e5m2_expected =
            fp8_e5m2_inputs.iter().map(|&value| f8e5m2::from_f32(value).unwrap()).collect::<Vec<_>>();
        cases.push(operation_case(
            "f32_to_f8e5m2_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
            vec![Array::vector(fp8_e5m2_inputs).unwrap()],
            Array::vector(fp8_e5m2_expected).unwrap(),
        ));
        let pow_bases = vec![-2.0f32, -2.0, -2.0, 0.0, -0.0, -0.0, 2.0, -4.0];
        let pow_exponents = vec![2.0f32, 3.0, 0.5, 0.0, 2.0, 3.0, -2.0, -2.0];
        let pow_expected = vec![4.0f32, -8.0, f32::NAN, 1.0, 0.0, -0.0, 0.25, 0.0625];
        let mut pow_case = operation_case(
            "pow_f32_special",
            ArrayOperation::Pow(PowOperation::new()),
            vec![Array::vector(pow_bases).unwrap(), Array::vector(pow_exponents).unwrap()],
            Array::vector(pow_expected).unwrap(),
        );
        pow_case.comparison = Comparison::AnyNan;
        cases.push(pow_case);
        cases.push(operation_case(
            "logistic_f32_vector",
            ArrayOperation::Logistic(LogisticOperation::new()),
            vec![Array::vector(vec![-110.0f32, 0.0, 100.0, f32::INFINITY]).unwrap()],
            Array::vector(vec![0.0f32, 0.5, 1.0, 1.0]).unwrap(),
        ));
        cases.push(operation_case(
            "i32_to_boolean_vector",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
            vec![Array::vector(vec![0i32, 1, -1, i32::MIN, i32::MAX]).unwrap()],
            Array::vector(vec![false, true, true, true, true]).unwrap(),
        ));
        let f16_fp8_inputs = [0.0f32, 464.0, 465.0, 61440.0, -61440.0, f32::INFINITY, f32::NAN]
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>();
        cases.push(operation_case(
            "f16_to_f8e5m2_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
            vec![Array::vector(f16_fp8_inputs.clone()).unwrap()],
            Array::vector(f16_fp8_inputs.iter().map(|&value| f8e5m2::from_f32(value.to_f32()).unwrap()).collect())
                .unwrap(),
        ));
        let bf16_fp8_inputs = [0.0f32, 464.0, 468.0, -468.0, f32::NEG_INFINITY, f32::NAN]
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        cases.push(operation_case(
            "bf16_to_f8e4m3fn_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
            vec![Array::vector(bf16_fp8_inputs.clone()).unwrap()],
            Array::vector(bf16_fp8_inputs.iter().map(|&value| f8e4m3fn::from_f32(value.to_f32()).unwrap()).collect())
                .unwrap(),
        ));
        let atomic_inputs = (0..384).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
        let atomic_expected = 10.0f32 + atomic_inputs.iter().sum::<f32>();
        cases.push(Case {
            name: "parallel_sum_atomic_f32",
            definition: parallel_sum::definition(
                &ArrayType::new_static(DataType::F32, [384]),
                &ArrayType::scalar(DataType::F32),
            )
            .unwrap(),
            inputs: vec![Array::vector(atomic_inputs).unwrap(), Array::scalar(10.0f32).unwrap()],
            expected: Array::scalar(atomic_expected).unwrap(),
            comparison: Comparison::ExactBits,
        });
        cases
    }

    /// Creates kernels whose arrays all use partition views, which cover ranks 1, 3 and 4, narrow data types, tiles of
    /// one row, slices and tile indices inside nested loops and conditions.
    fn complete_tile_cases() -> Vec<Case> {
        #[kernel(crate = "ryft_kernels", grid(i = 4))]
        fn copy_vector(
            #[input(data_type = Boolean, rank = 1)] input: &Array,
            #[output(data_type = Boolean, shape = [16], block = [4], index = [i])] output: &mut Array,
        ) {
            let tiles = input.tiles([4]);
            output.store(tiles.load([i]));
        }

        #[kernel(crate = "ryft_kernels", grid(i = 2, j = 3))]
        fn copy_volume(
            #[input(data_type = F8E4M3FN, rank = 3)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [4, 3, 4], block = [2, 1, 4], index = [i, j, 0])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 1, 4]);
            output.store(tiles.load([i, j, 1]));
        }

        #[kernel(crate = "ryft_kernels", grid(group = 2, head = 3))]
        fn copy_heads(
            #[input(data_type = BF16, rank = 4)] input: &Array,
            #[output(data_type = BF16, shape = [4, 3, 1, 4], block = [2, 1, 1, 4], index = [group, head, 0, 0])]
            output: &mut Array,
        ) {
            let tiles = input.tiles([2, 1, 1, 4]);
            output.store(tiles.load([group, head, 1, 0]));
        }

        #[kernel(crate = "ryft_kernels")]
        fn select_row(
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[input(data_type = U8, rank = 0)] row: &Array,
            #[output(data_type = F32, shape = [1, 16])] output: &mut Array,
        ) {
            let tiles = rows.tiles([1, 16]);
            output.store(tiles.load([row.load(), 0]));
        }

        #[kernel(crate = "ryft_kernels")]
        fn sum_slice(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [16, 16])] output: &mut Array,
        ) {
            let tiles = input.slice([16..48, ..]).tiles([16, 16]);
            let mut total = zeros::<f32>([16, 16]);

            for row in 0..2 {
                for column in 0..2 {
                    if row == column {
                        total += tiles.load([row, column]);
                    }
                }
            }

            output.store(total);
        }

        #[kernel(crate = "ryft_kernels")]
        fn sum_products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [64, 64])] output: &mut Array,
        ) {
            let rows = left.tiles([64, 64]);
            let columns = right.load();
            let count = limit.load();
            let mut total = zeros::<f32>([64, 64]);
            let mut index = 0u32;

            #[bound(2)]
            while index < count {
                total += rows.load([index, 0]).dot::<f32>(columns);
                index += 1u32;
            }

            output.store(total);
        }

        let vector = Array::vector((0..16).map(|index| index % 3 == 0).collect()).unwrap();

        // Both copies select the second group of four elements from each group of eight.
        let volume = (0..96).map(|index| f8e4m3fn::from_f32((index % 32) as f32 - 16.0).unwrap()).collect::<Vec<_>>();
        let heads = (0..96).map(|index| bf16::from_f32(index as f32)).collect::<Vec<_>>();
        let moved_volume = volume.as_chunks::<8>().0.iter().flat_map(|chunk| &chunk[4..]).copied().collect::<Vec<_>>();
        let moved_heads = heads.as_chunks::<8>().0.iter().flat_map(|chunk| &chunk[4..]).copied().collect::<Vec<_>>();
        let volume = Array::from_elements(ArrayType::new_static(DataType::F8E4M3FN, [4, 3, 8]), &volume).unwrap();
        let heads = Array::from_elements(ArrayType::new_static(DataType::BF16, [4, 3, 2, 4]), &heads).unwrap();

        let rows = Array::matrix(256, 16, (0..256 * 16).map(|index| index as f32).collect()).unwrap();
        let row = Array::scalar(200u8).unwrap();
        let selected = Array::matrix(1, 16, (200 * 16..201 * 16).map(|index| index as f32).collect()).unwrap();

        // Add the diagonal tiles of the slice that starts at row 16.
        let matrix = Array::matrix(48, 32, (0..48 * 32).map(|index| index as f32).collect()).unwrap();
        let sums = (0..256)
            .map(|index| {
                let position = (16 + index / 16) * 32 + index % 16;
                (2 * position + 16 * 32 + 16) as f32
            })
            .collect();

        // In the first product, the first two terms encode the row and column. The other 62 terms each add one, giving
        // 128 + 64 * row + column. Every output is distinct and exactly representable.
        let left = (0..128 * 64).map(|index| {
            let row = index / 64;
            let value = if index % 64 == 0 { row % 64 + 1 } else { 1 };
            bf16::from_f32(((1 + row / 64) * value) as f32)
        });
        let left = Array::matrix(128, 64, left.collect()).unwrap();
        let right = (0..64 * 64).map(|index| {
            let value = match index / 64 {
                0 => 64,
                1 => index % 64 + 2,
                _ => 1,
            };
            bf16::from_f32(value as f32)
        });
        let right = Array::matrix(64, 64, right.collect()).unwrap();

        // The unsigned limit exceeds the bound, so both tiles contribute. The second tile is twice the first.
        let limit = Array::scalar(u32::MAX).unwrap();
        let products = (0..64 * 64).map(|index| (3 * (128 + index)) as f32).collect();

        [
            ("complete_tiles_vector", copy_vector::definition(&vector.r#type()).unwrap(), vec![vector.clone()], vector),
            (
                "complete_tiles_volume",
                copy_volume::definition(&volume.r#type()).unwrap(),
                vec![volume],
                Array::from_elements(ArrayType::new_static(DataType::F8E4M3FN, [4, 3, 4]), &moved_volume).unwrap(),
            ),
            (
                "complete_tiles_heads",
                copy_heads::definition(&heads.r#type()).unwrap(),
                vec![heads],
                Array::from_elements(ArrayType::new_static(DataType::BF16, [4, 3, 1, 4]), &moved_heads).unwrap(),
            ),
            (
                "complete_tiles_row",
                select_row::definition(&rows.r#type(), &row.r#type()).unwrap(),
                vec![rows, row],
                selected,
            ),
            (
                "complete_tiles_slice",
                sum_slice::definition(&matrix.r#type()).unwrap(),
                vec![matrix],
                Array::matrix(16, 16, sums).unwrap(),
            ),
            (
                "complete_tiles_products",
                sum_products::definition(&left.r#type(), &right.r#type(), &limit.r#type()).unwrap(),
                vec![left, right, limit],
                Array::matrix(64, 64, products).unwrap(),
            ),
        ]
        .into_iter()
        .map(|(name, definition, inputs, expected)| Case {
            name,
            definition,
            inputs,
            expected,
            comparison: Comparison::ExactBits,
        })
        .collect()
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_configuration_key() {
        let adapter = <CuTileCustomCallAdapter as Default>::default();
        assert_eq!(adapter, CuTileCustomCallAdapter);
        assert_eq!(format!("{adapter:?}"), "CuTileCustomCallAdapter");
        let adapters = HashMap::from([(adapter, "cutile")]);
        assert_eq!(adapters.get(&CuTileCustomCallAdapter), Some(&"cutile"));

        assert_eq!(
            String::from_utf8(KernelCustomCallAdapter::<CompiledKernel>::configuration_key(&adapter).unwrap()).unwrap(),
            format!(
                "cuTile embedding 1; compiler schema {}; cutile_python_v2; \
                 CUDA envelope {} with binary image and effective input and output layouts; \
                 static i32 shapes and strides",
                COMPILER_SCHEMA_VERSION,
                CudaKernelCustomCallAdapter::ENVELOPE_VERSION,
            ),
        );
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call() {
        let (definition, output) = fixture_output();
        let verified = definition.verify().unwrap();
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        assert_eq!(raw.effect_class(), None);
        assert_eq!(raw.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(raw.input_output_aliases(), &[CustomCallInputOutputAlias::new(0, 0)]);
        assert_eq!(
            raw.attributes().iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(),
            [RUNTIME_REQUIREMENTS_ATTRIBUTE, "ryft.cuda.image", "ryft.cuda.metadata", "ryft.cuda.sha256"],
        );

        let (decoded, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap();
        assert_eq!(decoded.parameters(), output.arguments());
        assert!(decoded.row_major_layouts());
        assert!(!decoded.assertions());
        assert_eq!(&artifact, output.artifact());

        let custom_call =
            KernelCustomCall::from_output(&verified, output.configuration_key(), &output, &CuTileCustomCallAdapter)
                .unwrap();
        assert!(CuTileCustomCallAdapter.accepts_cached_call(&verified, custom_call.operation()));
        assert_eq!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap().0,
            decoded,
        );
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_intrinsics() {
        let definition = intrinsic_product();
        let kernel = definition.verify().unwrap();
        let output = fixture_output_for(&kernel);
        let call = CuTileCustomCallAdapter.custom_call(&kernel, &output).unwrap();
        assert_eq!(call.effect_class(), None);
        assert_eq!(call.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert!(call.input_output_aliases().is_empty());

        let (adapter, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&kernel, &call).unwrap();
        assert_eq!(adapter.parameters(), output.arguments());
        assert_eq!(&artifact, output.artifact());
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_split_copy() {
        let definition = split_copy(1 << 20);
        let verified = definition.verify().unwrap();
        let output = fixture_output_for(&verified);
        let call = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        // XLA provides functional buffers. Reconstructing the same call for direct use restores the span checks.
        let executable = embedded_artifact(&call);
        assert!(executable.input_snapshots().is_none());
        let (_, direct) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &call).unwrap();
        assert!(direct.input_snapshots().is_some());
        assert_eq!(&direct, output.artifact());

        // A custom grid must still use the full snapshot after recovering an artifact from the envelope.
        let dimensions = direct.launch_dimensions().with_grid([512, 1, 1]).unwrap();
        let variant = direct.with_launch_dimensions(dimensions);
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true);
        let call = adapter.custom_call(&verified, &variant).unwrap();
        let (_, restored) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &call).unwrap();
        assert_eq!(restored.input_snapshots().unwrap().section_output(dimensions), None);
        assert_eq!(restored, variant);
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_split_sum() {
        let sum = split_sum(1 << 20, true);
        let copy = split_sum(1 << 20, false);
        let sum = sum.verify().unwrap();
        let copy = copy.verify().unwrap();
        let output = fixture_output_for(&sum);

        // Both bodies declare the same arrays. Restoring the sum as a copy could drop the second input's snapshot and
        // enable sections that advance just the first input and the output.
        let raw = CuTileCustomCallAdapter.custom_call(&sum, &output).unwrap();
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&copy, &raw),
            Err(KernelCallError::Invalid { message })
                if message == "ambiguous CUDA snapshot bindings require an annotated kernel call",
        ));

        // The generic adapter must also reject the mismatch before attaching the copy's identity.
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true);
        assert!(matches!(
            adapter.custom_call(&copy, output.artifact()),
            Err(KernelCallError::Invalid { message })
                if message == "the CUDA snapshot bindings differ from the verified kernel",
        ));

        let call =
            KernelCustomCall::from_output(&sum, output.configuration_key(), &output, &CuTileCustomCallAdapter).unwrap();
        let (_, restored) = CudaKernelCustomCallAdapter::from_custom_call(&sum, call.operation()).unwrap();
        assert_eq!(&restored, output.artifact());
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&copy, call.operation()),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_rejects_mismatched_kernels() {
        let (definition, output) = fixture_output();
        let mismatched_parameter_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 4]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mismatched_parameter: KernelDefinition =
            KernelDefinition::trace(mismatched_parameter_call, |(references, _)| {
                references[0].write(&references[0].read()?)
            })
            .unwrap();
        let mismatched_parameter = mismatched_parameter.verify().unwrap();

        assert!(matches!(
            CuTileCustomCallAdapter.custom_call(&mismatched_parameter, &output),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile parameter types differ from the logical kernel boundary",
        ));

        // Reject an artifact compiled from a different body with the same logical parameter boundary.
        let mismatched_body: KernelDefinition =
            KernelDefinition::trace(definition.operation().clone(), |(references, _)| {
                let value = references[0].read()?;
                references[0].write(&value)?;
                references[0].write(&value)
            })
            .unwrap();
        let mismatched_body = mismatched_body.verify().unwrap();

        assert!(matches!(
            CuTileCustomCallAdapter.custom_call(&mismatched_body, &output),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile artifact belongs to a different kernel definition",
        ));
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_preserves_assertions() {
        // Every unsigned 32-bit value fits the dimension bounds, so the conversion itself cannot fail.
        let dimension_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let dimension_definition: KernelDefinition = KernelDefinition::trace(dimension_call, |(references, _)| {
            let context = references[0].context();
            let raw = references[0].read()?;
            let dimension = context
                .bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                        DimensionVariable::new("d", DimensionBounds::unbounded()).into(),
                    )),
                    vec![],
                    std::slice::from_ref(&raw),
                )?
                .remove(0);

            let scalar = context
                .bind(
                    ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                    vec![],
                    std::slice::from_ref(&dimension),
                )?
                .remove(0);
            references[1].write(&scalar)
        })
        .unwrap();

        let dimension_verified = dimension_definition.verify().unwrap();
        let dimension_output = fixture_output_for(&dimension_verified);
        let dimension_raw = CuTileCustomCallAdapter.custom_call(&dimension_verified, &dimension_output).unwrap();
        assert_eq!(dimension_raw.effect_class(), Some(EffectClass::OrderedAssertion));
        let (dimension_decoded, _) =
            CudaKernelCustomCallAdapter::from_custom_call(&dimension_verified, &dimension_raw).unwrap();
        assert!(dimension_decoded.assertions());

        // Loop bounds justify the two checked tile indices, but the enclosing call still sequences assertions.
        let product = partial_matmul();
        let verified = product.verify().unwrap();
        let output = fixture_output_for(&verified);
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(raw.effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap().0.assertions());

        // Limiting an index at runtime must preserve the same token chain as a proven conversion.
        let rows = selected_rows();
        let verified = rows.verify().unwrap();
        let output = fixture_output_with_options(&verified, &Options::new().with_clamped_indices(true));
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(raw.effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap().0.assertions());
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_cache_update() {
        // The custom call must alias its result to the cache to retain elements outside the selected dynamic row.
        // The constant tile coordinates need no assertion.
        let definition = cache_update();
        let verified = definition.verify().unwrap();
        let output = fixture_output_for(&verified);
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        assert_eq!(raw.effect_class(), None);
        assert_eq!(raw.input_output_aliases(), &[CustomCallInputOutputAlias::new(2, 0)]);

        let (decoded, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap();
        assert!(!decoded.assertions());
        assert_eq!(decoded.parameters(), output.arguments());
        assert_eq!(&artifact, output.artifact());
    }

    #[test]
    fn test_target_runtime() {
        let target = Target::new(12, 1).unwrap();
        assert!(target.runtime(TypeId::of::<NoKernelExtension>()).is_some());
        assert!(target.runtime(TypeId::of::<TileIntrinsic>()).is_some());
        assert!(target.runtime(TypeId::of::<()>()).is_none());
    }

    #[test]
    fn test_target_admit_execution() {
        // Admit CUDA 12.0, CUDA 12.9, and CUDA 13.4 PJRT platforms across supported target architectures when all
        // devices match.
        for platform_version in ["cuda 12000", "cuda 12090", "cuda 13040"] {
            for (major, minor) in [(8, 0), (9, 0), (10, 0), (12, 1)] {
                let target = Target::new(major, minor).unwrap();
                let capability = format!("{major}.{minor}");
                let execution = facts_with(platform_version, vec![device(&capability), device(&capability)]);
                assert_eq!(target.admit_execution(&execution), Ok(()));
            }
        }

        // Admit newer PJRT minor versions on the same major API version.
        let target = Target::new(12, 1).unwrap();
        let newer_minor = KernelExecutionFacts::new(
            "cuda",
            "CUDA 13040",
            Version { major: VERSION.major, minor: VERSION.minor + 1 },
            true,
            BTreeMap::new(),
            vec![device("12.1")],
        );
        assert_eq!(target.admit_execution(&newer_minor), Ok(()));

        // Reject non-CUDA PJRT platforms.
        for platform_name in ["cpu", "rocm"] {
            let execution = KernelExecutionFacts::new(
                platform_name,
                "cuda 13040",
                VERSION,
                true,
                BTreeMap::new(),
                vec![device("12.1")],
            );
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a CUDA 12.0 or newer PJRT platform",
            ));
        }

        // Reject CUDA 11 and malformed PJRT platform versions.
        for platform_version in ["cuda 11080", "cuda 13.4", ""] {
            let execution = facts_with(platform_version, vec![device("12.1")]);
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a CUDA 12.0 or newer PJRT platform",
            ));
        }

        // Reject missing FFI extensions and incompatible PJRT major or older minor versions.
        let missing_ffi =
            KernelExecutionFacts::new("CUDA", "cuda 13040", VERSION, false, BTreeMap::new(), vec![device("12.1")]);
        assert!(matches!(
            target.admit_execution(&missing_ffi),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile requires a compatible PJRT FFI extension",
        ));

        let mut incompatible_versions = vec![
            Version { major: VERSION.major + 1, minor: VERSION.minor },
            Version { major: VERSION.major + 1, minor: VERSION.minor + 1 },
        ];
        if let Some(older_minor) = VERSION.minor.checked_sub(1) {
            incompatible_versions.push(Version { major: VERSION.major, minor: older_minor });
        }

        for incompatible_version in incompatible_versions {
            let execution = KernelExecutionFacts::new(
                "CUDA",
                "cuda 13040",
                incompatible_version,
                true,
                BTreeMap::new(),
                vec![device("12.1")],
            );

            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a compatible PJRT FFI extension",
            ));
        }

        // Reject empty device lists.
        let empty_devices = facts_with("cuda 13040", Vec::new());
        assert!(matches!(
            target.admit_execution(&empty_devices),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile execution requires at least one CUDA device",
        ));

        // Reject devices with missing, non-string, or mismatched compute capabilities, including heterogeneous meshes.
        for devices in [
            vec![device("10.0")],
            vec![device("12.1"), device("10.0")],
            vec![KernelDeviceFacts::new("GPU", BTreeMap::new())],
            vec![KernelDeviceFacts::new("GPU", BTreeMap::from([("compute_capability".to_owned(), Value::I64(121))]))],
        ] {
            let execution = facts_with("cuda 13040", devices);
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires exact device compute capability `12.1`",
            ));
        }
    }

    #[test]
    fn test_execution_cases() {
        for case in tile_cases().into_iter().chain(typed_cases()).chain(complete_tile_cases()) {
            let outputs = case.definition.interpret(case.inputs.clone(), 1024).unwrap();
            assert_eq!(outputs.len(), 1, "{}", case.name);
            case.check(&outputs[0], false);
        }

        let compiler = Compiler::new("tileiras");
        let target = Target::new(12, 1).unwrap();
        for case in complete_tile_cases() {
            let kernel = case.definition.verify().unwrap();
            let report = compiler.report(&kernel, &target, &Options::default(), &KernelSchedule::default());
            for parameter in 0..=case.inputs.len() {
                assert_eq!(report.require_applied(&format!("partition[{parameter}]")), Ok(()), "{}", case.name);
            }
        }
    }

    #[cfg(feature = "cuda-13")]
    mod execution {
        use std::env;

        use pretty_assertions::assert_eq;

        use ryft_core::{
            Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, ShardMapOptions, Sharding, ShardingDimension,
            shard_map,
        };
        use ryft_kernels::{KernelCallContext, KernelCompilerConfiguration};
        use ryft_xla::{
            Array as XlaArray, ArrayCompilationTracer, ArrayTracer, CompilationOptions, CompiledFunction,
            CompiledKernel, FromPjrt, KernelCompilerBinding, RuntimeExtensions, Session, compile,
        };

        use crate::xla::DeviceExtension;
        use crate::xla::tests::cuda_client;

        use super::*;

        /// Returns a session on the configured CUDA client along with the target of its first device. Returns [`None`]
        /// if the environment does not enable these tests.
        fn session() -> Option<(Session, Target)> {
            if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").as_deref() != Ok("1") {
                return None;
            }

            let (_, client) = cuda_client().unwrap()?;
            let session = Session::builder().client(client).build().unwrap();
            let capability = client.addressable_devices().unwrap()[0].cuda_compute_capability().unwrap();
            Some((session, Target::new(capability.major(), capability.minor()).unwrap()))
        }

        /// Returns a mesh with only the first device of `session`, whose axis has the provided type.
        fn device_mesh(session: &Session, r#type: MeshAxisType) -> DeviceMesh {
            let device = Device::from_pjrt(&session.client().addressable_devices().unwrap()[0]).unwrap();
            let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 1, r#type).unwrap()]).unwrap();
            DeviceMesh::new(mesh, vec![device]).unwrap()
        }

        /// Returns a binding of `compiler` for `target` with the default options and schedule.
        fn binding(compiler: Compiler, target: Target) -> KernelCompilerBinding {
            let (options, schedule) = (Options::default(), KernelSchedule::default());
            KernelCompilerBinding::new(compiler, target, options, schedule, CuTileCustomCallAdapter, 1024).unwrap()
        }

        /// Compiles and serializes `definition`, then executes it in a new session whose compiler carries only the
        /// recorded configuration. Passes the first input twice if `repeated` is `true`, and checks that the inputs
        /// keep their values.
        fn execute(
            session: &Session,
            target: Target,
            definition: &KernelDefinition,
            inputs: &[Array],
            repeated: bool,
        ) -> Array {
            let mesh = device_mesh(session, MeshAxisType::Auto);
            let compiler = Compiler::from_env();
            let configuration =
                compiler.configuration_key(&target, &Options::default(), &KernelSchedule::default()).unwrap();
            let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding(compiler, target));
            let bytes = session.compile_kernel(definition, options, 1024).unwrap().serialize().unwrap();

            // SAFETY: The new session only runs the kernel that this test compiled, whose adapter describes its buffers.
            // The test never captures graphs and awaits every execution.
            let provider = unsafe { runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
            let runtime = Session::builder().client(session.client()).runtime_extensions(extensions).build().unwrap();
            let deployment = binding(Compiler::from_configuration(&configuration).unwrap(), target);
            let restored = CompiledKernel::deserialize(&bytes, 1024).unwrap();
            let loaded = runtime.load_kernel(&restored, &deployment, &mesh).unwrap();

            let runtime = runtime.with_device_mesh(mesh);
            let mut arrays = inputs
                .iter()
                .map(|input| {
                    let r#type = input.r#type().into_owned();
                    XlaArray::from_host_buffer(&runtime, r#type, None, None, input.logical_bytes()).unwrap()
                })
                .collect::<Vec<_>>();
            if repeated {
                arrays[1] = arrays[0].clone();
            }

            let mut outputs = loaded.execute(arrays.clone()).unwrap();
            assert_eq!(outputs.len(), 1);
            let output = outputs.remove(0).copy_to_host().unwrap();
            for (array, input) in arrays.iter().zip(inputs) {
                assert_eq!(array.copy_to_host().unwrap().logical_bytes(), input.logical_bytes());
            }

            output
        }

        #[test]
        fn test_cu_tile_custom_call_adapter_executes_tiles() {
            let Some((session, target)) = session() else { return };
            for case in tile_cases().into_iter().chain(complete_tile_cases()) {
                case.check(&execute(&session, target, &case.definition, &case.inputs, false), true);
            }

            // Both input pointers refer to the same buffer.
            let input = Array::vector((0..1003).map(|index| index as f32 - 500.0).collect::<Vec<_>>()).unwrap();
            let expected = Array::vector((0..1003).map(|index| 2.0 * (index as f32 - 500.0)).collect::<Vec<_>>());
            let definition = vector_add::definition(&input.r#type(), &input.r#type()).unwrap();
            let output = execute(&session, target, &definition, &[input.clone(), input], true);
            assert_eq!(output, expected.unwrap());
        }

        #[test]
        fn test_cu_tile_custom_call_adapter_executes_typed_operations() {
            let Some((session, target)) = session() else { return };
            for case in typed_cases() {
                case.check(&execute(&session, target, &case.definition, &case.inputs, false), true);
            }
        }

        #[test]
        fn test_cu_tile_custom_call_adapter_executes_shard_map() {
            let Some((session, target)) = session() else { return };
            let mesh = device_mesh(&session, MeshAxisType::Manual);
            let logical_mesh = mesh.logical_mesh().clone();
            let sharding = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
            let r#type = ArrayType::new_static(DataType::F32, [17]).with_sharding(sharding.clone()).unwrap();
            let options = CompilationOptions::new(mesh.clone())
                .with_kernel_compiler_binding(binding(Compiler::from_env(), target));

            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                |input: ArrayCompilationTracer| {
                    let increment = |local: ArrayTracer| {
                        // The kernel is physical, and its call accepts the local shard as it is placed.
                        let local_type = local.r#type().into_owned().with_sharding(None::<Sharding>).unwrap();
                        let ones = Array::from_elements(local_type.clone(), &[1.0f32; 17]).unwrap();
                        let parameter =
                            KernelParameter::whole_array(local_type, KernelParameterAccess::ReadWrite).unwrap();
                        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

                        // Only running the kernel can add one. A plain copy would also pass if XLA skipped the call.
                        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                            let context = references[0].context();
                            let one = ArrayOperation::Constant(ConstantOperation::new(ones.clone()));
                            let one = context.bind(one, vec![], &[])?.remove(0);
                            let inputs = [references[0].read()?, one];
                            let add = ArrayOperation::Add(AddOperation::new());
                            references[0].write(&context.bind(add, vec![], &inputs)?.remove(0))
                        })
                        .unwrap();

                        let context = local.value().context();
                        Ok(context.call_projected_kernel(&definition, std::slice::from_ref(&local))?.remove(0))
                    };

                    let options = ShardMapOptions::new();
                    shard_map(increment, input, logical_mesh.clone(), sharding.clone(), sharding.clone(), options)
                        .unwrap()
                },
                r#type.clone(),
                &session,
                options,
            )
            .unwrap();

            let values = (0..17).map(|value| value as f32 - 8.0).collect::<Vec<_>>();
            let expected = values.iter().map(|value| value + 1.0).collect::<Vec<_>>();
            let bytes = values.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
            let input = XlaArray::from_host_buffer(&session.with_device_mesh(mesh), r#type, None, None, bytes).unwrap();
            let output = compiled.executable().execute(&session, input).unwrap();
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);
        }
    }
}
