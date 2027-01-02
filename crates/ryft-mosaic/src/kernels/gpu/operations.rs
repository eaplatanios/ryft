//! Native operations for Mosaic GPU kernels.
//!
//! [`GpuOperation`] extends [`KernelOperation`] with matrix products, tile conversions, atomic updates and tracing.
//! Its [`Operation`] implementation checks the input types and records effects during staging. [`KernelExtension`]
//! describes when writes become visible and encodes the payload for the kernel's semantic key.
//! [`Compiler`](crate::kernels::gpu::Compiler) then checks the target and tile sizes before lowering the kernel.

use std::borrow::Cow;
use std::fmt::{Display, Formatter};
use std::sync::LazyLock;

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable, DotDimensionNumbers, DotOperation,
    EffectClass, EffectClasses, Effects, Nvfp4GlobalScaling, Nvfp4ScaleSelection, Operation, OperationFormatter,
    ProgramError, ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation, ReferenceEffect,
    RegionInterface, StagingContext, Tracer, TypeError,
};
use ryft_kernels::{
    KernelExtension, KernelExtensionMemorySemantics, KernelOperation, KernelReferenceSlice, KernelSliceIndex,
    NoKernelExtension,
};

use crate::kernels::gpu::native::NativeBlock;
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::tmem::{TmemAccess, block_scaled_shape};
use crate::kernels::gpu::{accumulation_type, supports_product};

/// Kernel extensions that the Mosaic GPU compiler accepts. [`NoKernelExtension`] is for portable kernels and
/// [`GpuOperation`] for kernels that select GPU instructions.
///
/// This trait is sealed. Verification checks the signature and the effects of the original extension, so the compiler
/// must lower exactly that operation. A conversion written outside this crate could change either of them.
pub trait GpuExtension: KernelExtension + sealed::Sealed {
    /// Returns the operation that the compiler lowers.
    fn operation(&self) -> GpuOperation;
}

impl GpuExtension for NoKernelExtension {
    #[inline]
    fn operation(&self) -> GpuOperation {
        match *self {}
    }
}

impl GpuExtension for GpuOperation {
    #[inline]
    fn operation(&self) -> GpuOperation {
        *self
    }
}

/// Restricts [`GpuExtension`] to the implementations in this module.
mod sealed {
    /// Marker for the extensions that the compiler can lower.
    pub trait Sealed {}

    impl Sealed for ryft_kernels::NoKernelExtension {}
    impl Sealed for super::GpuOperation {}
}

/// Operations whose instruction selection is part of the kernel contract.
///
/// These operations use canonical array values and Ryft's ordinary staging machinery. They require a compiler that
/// implements the exact instruction family. A scalar fallback is invalid. Target admission checks architecture,
/// participating threads, input shapes and storage before constructing native code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GpuOperation {
    /// A [`TmemOperation`](super::TmemOperation) that manages tensor memory or issues an asynchronous
    /// product on datacenter Blackwell. It acts on whole allocations unless the [`TmemAccess`] has
    /// [slices](TmemAccess::with_slice). Any runtime indices of the slices follow the ordinary inputs
    /// in the order that [`TmemAccess`] describes.
    Tmem(TmemAccess),

    /// Encodes a tile of activations or weights, or reconstructs one for a matrix product.
    Quantization(QuantizationOperation),

    /// Combines each element of a global or scratch reference with the corresponding element of an array.
    Atomic(AtomicOperation),

    /// Appends a [trace event](super::trace_event) to the current program's buffer.
    Trace {
        /// Caller-defined identifier stored alongside the timestamp.
        id: u32,
    },

    /// An unchecked register computation with an explicit [`NativeBlock`] declaration. The compiler admits it only when
    /// the caller opts in for this exact kernel.
    Native(NativeBlock),

    /// Packs a matrix into row-major tiles of eight rows and `bytes` bytes per row. Within each tile the 16-byte sector
    /// index is combined by exclusive or with the index of its 128-byte group. The result has the same shape and
    /// element type as the input. Only its linear order changes.
    ///
    /// Use [`MatrixRef::swizzled`](super::MatrixRef::swizzled) to read and write references in this layout.
    Swizzle {
        /// Bytes per tile row, one of 16, 32, 64 and 128. A 16-byte row has only one sector.
        bytes: u8,

        /// Whether to restore ordinary matrix order from the packed tiles.
        inverse: bool,
    },

    /// Warp matrix multiplication with an initial `F32` accumulator. The inputs are the accumulator `[M, N]` followed
    /// by two `F16` or two `BF16` matrices `[M, K]` and `[K, N]`. Each warp starts with a 16-by-8 tile of the
    /// accumulator and updates it in registers with successive 16-element slices along `K` using `mma.sync`. Native
    /// rounding applies at each step, so adding the accumulator to a completed product can give a different result.
    ///
    /// The matrices must have static, positive `M`, `N` and `K` divisible by 16, 8 and 16 respectively. Target
    /// admission requires a whole number of warps.
    WarpMma,

    /// Hopper warpgroup product of two matrices of shapes `[64, K]` and `[K, N]`. The matrices must have the same `I8`,
    /// `F16` or `BF16` type, or each can independently use `F8E4M3FN` or `F8E5M2`. The rounding rules are those of the
    /// native WGMMA instruction.
    ///
    /// Products of `I8` matrices accumulate in `I32` and wrap on overflow. All others accumulate in `F32`, except that
    /// `F16`, `F8E4M3FN` and `F8E5M2` matrices also accept an initial `F16` accumulator and then return `F16`. The
    /// hardware guarantees at least half precision for an `F16` sum but leaves its evaluation order, rounding and
    /// treatment of subnormals open. Host interpretation rounds to `F16` after every instruction, so the results can
    /// differ.
    ///
    /// Target admission requires one warpgroup of 128 threads and a positive `N` divisible by 8 and no larger than 256.
    /// Above 32, `I8` products require an `N` divisible by 16. Each instruction contracts 32 bytes of each row or
    /// column. The positive contraction size `K` must therefore be divisible by 16 for 16-bit elements and by 32 for
    /// 8-bit elements.
    Wgmma {
        /// Whether an additional first input of shape `[64, N]` supplies the initial accumulator instead of zero. The
        /// first instruction updates the supplied values in registers, so rounding can differ from adding them to the
        /// finished product.
        accumulate: bool,
    },

    /// Multiplies two immutable tiles with block scales on datacenter Blackwell. Both formats produce an `F32` array of
    /// shape `[M, N]` with native rounding. The accumulator starts at zero unless the product accumulates directly into
    /// an exclusive loop sum. Apply any outer scales separately.
    ///
    ///   - `MXFP8` uses [`TmemOperation::MmaBlockScaled`](super::TmemOperation::MmaBlockScaled) with `F8E4M3FN` arrays
    ///     `[M, K]` and `[K, N]`, followed by `F8E8M0FNU` scales `[M, K / 32]` and `[N, K / 32]`. Only the right scales
    ///     are transposed.
    ///   - `NVFP4` uses [`TmemOperation::MmaNvfp4`](super::TmemOperation::MmaNvfp4) with packed `U8` arrays
    ///     `[M, K / 2]` and `[N, K / 2]`, followed by signed `F8E4M3FN` scales `[M, K / 16]` and `[N, K / 16]`. Both
    ///     right inputs are transposed. Each byte holds two `E2M1` values with the earlier contraction element in the
    ///     low nibble.
    ///
    /// `M` must be 128 or 256, `N` a power of two from 32 through 512, and `K` a positive multiple of 32 for `MXFP8` or
    /// 64 for `NVFP4`. Scale storage supports up to 128 blocks along `K`. The compiler may split the output columns and
    /// their scales across instructions.
    BlockScaledMatmul,

    /// Dense Blackwell `NVFP4` multiplication with `F32` accumulation, tensor scaling, and an `F32` addend.
    ///
    /// Inputs are packed `U8` arrays `[M, K / 2]` and `[N, K / 2]`, signed `F8E4M3FN` block scales `[M, K / 16]` and
    /// `[N, K / 16]`, and an `F32` addend `[M, N]`. Each byte holds two `E2M1` values, with the earlier contraction
    /// element in the low nibble. The right-hand side input and its scales are stored transposed. Every bit pattern in
    /// the packed arrays denotes an `E2M1` value, including signed zero.
    ///
    /// A scale applies to 16 consecutive contraction elements. Its sign is folded into those `E2M1` values before
    /// multiplication with unsigned scales. NaN scales remain NaNs. The native product uses `F32` accumulation. The
    /// result is `tensor_scale * product + addend`, with separate `F32` multiplication and addition after the native
    /// product. Omitting the tensor scale means exactly `1.0f32`. Native accumulation order and rounding apply. No
    /// input quantization, saturation, sparsity, or conversion of the result is implicit.
    ///
    /// Native admission requires complete 16-by-8-by-64 tiles on compute capability 12.0 or 12.1.
    Nvfp4 {
        /// Whether a sixth input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },

    /// Pairwise sparse Blackwell `NVFP4` multiplication with explicit ordered pair metadata.
    ///
    /// The compressed left-hand side input and the transposed right-hand side input are packed `U8` arrays of shape
    /// `[M, K / 4]` and `[N, K / 2]`. They are followed by signed `F8E4M3FN` scales `[M, K / 32]` and `[N, K / 32]`,
    /// an `F32` addend `[M, N]` and `U8` metadata `[M, K / 8]`. For every eight logical elements of the left-hand side
    /// input, pairwise 4:8 sparsity retains two ordered adjacent pairs. The metadata byte for each group is one of
    /// `0x4`, `0x8`, `0x9`, `0xc`, `0xd` or `0xe`. The low two bits select the first pair and the next two bits select
    /// the second pair. Compressed values retain their original order, with earlier elements in the low nibble. Omitted
    /// pairs denote zero.
    ///
    /// Each scale spans 32 logical contraction elements, including 16 retained values on the left. Signed scale
    /// handling, `F32` product accumulation, and final tensor multiplication/addition follow [`Self::Nvfp4`]. This
    /// scale span differs from the dense operation's 16 logical elements. A seventh scalar `F32` input supplies the
    /// optional tensor scale. Native admission requires complete 16-by-8-by-128 tiles on compute capability 12.0 or
    /// 12.1. Invalid runtime metadata raises an ordered assertion before any native sparse instruction.
    Nvfp4Sparse {
        /// Whether a seventh input supplies a scalar `F32` tensor scale.
        tensor_scale: bool,
    },

    /// Pauses the block until the group has run this rank's [peer protocol](ryft_kernels::PeerProtocol) up to its next
    /// [run](ryft_kernels::PeerStep::Run). The inputs are references to whole output parameters. Stage this operation
    /// through [`ExplicitKernel::exchange`](super::ExplicitKernel::exchange).
    Exchange(Exchange),
}

impl GpuOperation {
    /// Checks the lengths of the two reference slices before tracing an exchange.
    pub(super) fn exchange(publish: usize, receive: usize) -> Result<Self, TypeError> {
        match publish.checked_add(receive) {
            None => Err(TypeError::invalid("the number of exchange references overflows `usize`")),
            Some(0) => Err(TypeError::invalid("an exchange point requires at least one reference")),
            Some(_) => Ok(Self::Exchange(Exchange { publish, receive })),
        }
    }
}

impl Display for GpuOperation {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for GpuOperation {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match self {
            Self::Tmem(access) => access.operation().name(),
            Self::Quantization(operation) => operation.name(),
            Self::Atomic(operation) => match operation {
                AtomicOperation::Add => "mosaic_gpu.atomic_add",
                AtomicOperation::Min => "mosaic_gpu.atomic_min",
                AtomicOperation::Max => "mosaic_gpu.atomic_max",
                AtomicOperation::And => "mosaic_gpu.atomic_and",
                AtomicOperation::Or => "mosaic_gpu.atomic_or",
                AtomicOperation::Xor => "mosaic_gpu.atomic_xor",
            },
            Self::Trace { .. } => "mosaic_gpu.trace",
            Self::Native(_) => "mosaic_gpu.native",
            Self::Swizzle { .. } => "mosaic_gpu.swizzle",
            Self::WarpMma => "mosaic_gpu.warp_mma",
            Self::Wgmma { .. } => "mosaic_gpu.wgmma",
            Self::BlockScaledMatmul => "mosaic_gpu.block_scaled_matmul",
            Self::Nvfp4 { .. } => "mosaic_gpu.nvfp4",
            Self::Nvfp4Sparse { .. } => "mosaic_gpu.nvfp4_sparse",
            Self::Exchange(_) => "mosaic_gpu.exchange",
        }
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        if !region_interfaces.is_empty() {
            return Err(TypeError::invalid(format!("`{}` does not accept regions", self.name())));
        }

        match self {
            Self::Tmem(access) => access.infer_output_types(input_types),
            Self::Quantization(operation) => operation.infer_output_types(input_types),
            Self::Atomic(operation) => {
                let [ArrayIrType::Reference(destination), ArrayIrType::Array(update)] = input_types else {
                    return Err(TypeError::invalid(format!("`{}` requires a reference and an array", self.name())));
                };

                let integer =
                    matches!(update.data_type(), DataType::I32 | DataType::U32 | DataType::I64 | DataType::U64);
                let half = matches!(update.data_type(), DataType::F16 | DataType::BF16);
                let (supported, expected) = match operation {
                    AtomicOperation::Add => (half, "`F16` or `BF16`"),
                    AtomicOperation::Min | AtomicOperation::Max => {
                        (integer || half, "32-bit or 64-bit integer, `F16` or `BF16`")
                    }
                    _ => (integer, "32-bit or 64-bit integer"),
                };

                if destination.referent() != update || !supported {
                    return Err(TypeError::invalid(format!(
                        "`{}` requires matching {} types but got `{}` and `{}`",
                        self.name(),
                        expected,
                        destination.referent(),
                        update,
                    )));
                }

                Ok(vec![])
            }
            Self::Trace { .. } => {
                let valid = matches!(input_types, [ArrayIrType::Reference(buffer)]
                if buffer.referent().data_type() == DataType::U64
                    && buffer.referent().static_shape().is_some_and(|shape| {
                        matches!(shape.dimensions(), [words] if words % 2 == 1)
                    }));
                if !valid {
                    return Err(TypeError::invalid(
                        "`mosaic_gpu.trace` requires a reference to a static `U64` vector of odd length",
                    ));
                }

                Ok(vec![])
            }
            Self::Native(block) => block.infer_output_types(input_types),
            Self::Swizzle { bytes, .. } => {
                let [ArrayIrType::Array(input)] = input_types else {
                    return Err(TypeError::invalid("`mosaic_gpu.swizzle` requires one array input"));
                };

                let width = input.data_type().bit_width();
                if !matches!(bytes, 16 | 32 | 64 | 128)
                    || !matches!(width, 8 | 16 | 32 | 64)
                    || !input.static_shape().is_some_and(|shape| {
                        matches!(shape.dimensions(), &[rows, columns]
                            if rows > 0 && columns > 0 && rows.is_multiple_of(8)
                                && columns.is_multiple_of(usize::from(*bytes) * 8 / width))
                    })
                {
                    return Err(TypeError::invalid(format!(
                        "`mosaic_gpu.swizzle` requires a non-empty matrix of complete 8-row tiles with 16, 32, 64 or \
                         128 bytes per tile row but got `{input}` with {bytes} bytes",
                    )));
                }

                Ok(input_types.to_vec())
            }
            Self::WarpMma => {
                let [ArrayIrType::Array(accumulator), ArrayIrType::Array(left), ArrayIrType::Array(right)] =
                    input_types
                else {
                    return Err(TypeError::invalid("`mosaic_gpu.warp_mma` requires three array inputs"));
                };

                if !supports_warp_mma(left, right, [1, 0], false) {
                    return Err(TypeError::invalid(
                        "`mosaic_gpu.warp_mma` requires two `f16` or two `bf16` matrices [M, K] and [K, N] with \
                         positive M, N and K divisible by 16, 8 and 16 respectively",
                    ));
                }

                let outputs = DotOperation::matmul()
                    .with_accumulation_type(DataType::F32)
                    .infer_output_types(&[left.clone(), right.clone()], &[])?;
                if accumulator != &outputs[0] {
                    return Err(TypeError::invalid(format!(
                        "`mosaic_gpu.warp_mma` requires an accumulator of type `{}` but got `{accumulator}`",
                        outputs[0],
                    )));
                }

                Ok(outputs.into_iter().map(ArrayIrType::Array).collect())
            }
            Self::Wgmma { accumulate } => {
                let (accumulator, left, right) = match input_types {
                    [ArrayIrType::Array(left), ArrayIrType::Array(right)] if !accumulate => (None, left, right),
                    [ArrayIrType::Array(accumulator), ArrayIrType::Array(left), ArrayIrType::Array(right)]
                        if *accumulate =>
                    {
                        (Some(accumulator), left, right)
                    }
                    _ => {
                        return Err(TypeError::invalid(format!(
                            "`mosaic_gpu.wgmma` requires {} array inputs",
                            if *accumulate { "three" } else { "two" },
                        )));
                    }
                };

                let output = wgmma_output_type(left, right, accumulator.map(ArrayType::data_type))?;
                if let Some(accumulator) = accumulator
                    && accumulator != &output
                {
                    return Err(TypeError::invalid(format!(
                        "`mosaic_gpu.wgmma` requires an accumulator of type `{output}` but got `{accumulator}`",
                    )));
                }

                Ok(vec![ArrayIrType::Array(output)])
            }
            Self::BlockScaledMatmul => {
                let [
                    ArrayIrType::Array(left),
                    ArrayIrType::Array(right),
                    ArrayIrType::Array(left_scales),
                    ArrayIrType::Array(right_scales),
                ] = input_types
                else {
                    return Err(TypeError::invalid("`mosaic_gpu.block_scaled_matmul` requires four array inputs"));
                };

                // The explicit tensor memory products accept more element and scale types than this operation.
                let packed = left.data_type() == DataType::U8;
                let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
                if [left, right].iter().any(|input| input.data_type() == DataType::F8E5M2)
                    || left_scales.data_type() != scale_type
                    || !block_scaled_shape(left, right, left_scales, right_scales, packed).is_some_and(
                        |[_, columns]| {
                            (32..=512).contains(&columns)
                                && columns.is_power_of_two()
                                && (!packed
                                    || left.dimension(1).value().map(|bytes| bytes / 8)
                                        == left_scales.dimension(1).value())
                        },
                    )
                {
                    return Err(TypeError::invalid(format!(
                        "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                         with 128 or 256 rows and a power of two in [32, 512] columns but got `{left}`, `{right}`, \
                         `{left_scales}` and `{right_scales}`",
                    )));
                }

                ArrayType::check_matching_manual_variation(self.name(), &[left, right, left_scales, right_scales])?;

                // The contracted extent drops out of the result, so contracting packed pairs gives the same output
                // shape and placement as contracting logical elements. Only the right axis changes.
                let dimensions = DotDimensionNumbers::new(vec![1], vec![usize::from(packed)], vec![], vec![]);
                let inputs = [left, right].map(|input| input.clone().with_data_type(DataType::F32));
                DotOperation::new(dimensions)
                    .infer_output_types(&inputs, &[])
                    .map(|outputs| outputs.into_iter().map(ArrayIrType::Array).collect())
            }
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                let expected = self.base_input_count();
                if input_types.len() != expected {
                    return Err(TypeError::invalid(format!(
                        "`{}` expects {} inputs but got {}",
                        self.name(),
                        expected,
                        input_types.len(),
                    )));
                }

                let sparse = matches!(self, Self::Nvfp4Sparse { .. });
                let matrix_count = expected - usize::from(*tensor_scale);
                let inputs = input_types
                    .iter()
                    .map(|input| match input {
                        ArrayIrType::Array(array) => Ok(array),
                        _ => Err(TypeError::invalid(format!("`{}` requires array inputs", self.name()))),
                    })
                    .collect::<Result<Vec<_>, TypeError>>()?;
                let shapes = inputs[..matrix_count]
                    .iter()
                    .map(|input| {
                        input.static_shape().filter(|shape| shape.dimensions().len() == 2).ok_or_else(|| {
                            TypeError::invalid(format!("`{}` requires static rank-2 matrix inputs", self.name()))
                        })
                    })
                    .collect::<Result<Vec<_>, TypeError>>()?;

                let left = shapes[0].dimensions();
                let right = shapes[1].dimensions();
                if inputs[0].data_type() != DataType::U8
                    || inputs[1].data_type() != DataType::U8
                    || inputs[2].data_type() != DataType::F8E4M3FN
                    || inputs[3].data_type() != DataType::F8E4M3FN
                    || inputs[4].data_type() != DataType::F32
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` requires packed `u8` inputs, `f8e4m3fn` scales and an `f32` addend",
                        self.name(),
                    )));
                }

                if sparse && inputs[5].data_type() != DataType::U8 {
                    return Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must be a `u8` array"));
                }

                // One packed byte holds two elements. Sparse inputs retain half the elements on the left, so
                // each scale covers eight bytes on the left and sixteen on the right. One metadata byte describes
                // four retained elements.
                if left[1] == 0
                    || left[1] % 8 != 0
                    || left[1].checked_mul(if sparse { 2 } else { 1 }) != Some(right[1])
                    || shapes[2].dimensions() != [left[0], left[1] / 8]
                    || shapes[3].dimensions() != [right[0], right[1] / if sparse { 16 } else { 8 }]
                    || shapes[4].dimensions() != [left[0], right[0]]
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` input, scale and addend shapes are incompatible",
                        self.name(),
                    )));
                }

                if sparse && shapes[5].dimensions() != [left[0], left[1] / 2] {
                    return Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must have shape `[M, K / 8]`"));
                }

                if *tensor_scale
                    && (inputs[matrix_count].data_type() != DataType::F32 || inputs[matrix_count].rank() != 0)
                {
                    return Err(TypeError::invalid(format!(
                        "`{}` tensor scale must be a scalar `f32` array",
                        self.name(),
                    )));
                }

                Ok(vec![ArrayIrType::Array(inputs[4].clone())])
            }
            Self::Exchange(_) => {
                if input_types.len() != self.base_input_count()
                    || !input_types.iter().all(|input| matches!(input, ArrayIrType::Reference(_)))
                {
                    return Err(TypeError::invalid("`mosaic_gpu.exchange` requires at least one array reference"));
                }
                Ok(vec![])
            }
        }
    }

    fn effects(&self) -> Cow<'_, Effects> {
        /// Declares an update of the first input with no additional reference effects.
        fn update(mode: ReferenceAccessMode) -> Effects {
            Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Access { input_index: 0, mode }]).unwrap()
        }

        static ATOMIC: LazyLock<Effects> = LazyLock::new(|| update(ReferenceAccessMode::AtomicAccumulate));
        static TRACE: LazyLock<Effects> = LazyLock::new(|| update(ReferenceAccessMode::ReadWrite));

        match self {
            Self::Tmem(access) => access.effects(),
            Self::Atomic(_) => Cow::Borrowed(&ATOMIC),
            Self::Trace { .. } => Cow::Borrowed(&TRACE),
            Self::Quantization(_)
            | Self::Native(_)
            | Self::Swizzle { .. }
            | Self::WarpMma
            | Self::Wgmma { .. }
            | Self::BlockScaledMatmul
            | Self::Nvfp4 { .. } => Cow::Borrowed(Effects::empty()),
            Self::Nvfp4Sparse { .. } => {
                Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)))
            }
            Self::Exchange(Exchange { publish, receive }) => {
                let reads = (0..*publish).map(|index| (index, ReferenceAccessMode::Read));
                let writes = (*publish..publish + receive).map(|index| (index, ReferenceAccessMode::Write));
                let accesses = reads.chain(writes);
                let accesses = accesses.map(|(input_index, mode)| ReferenceEffect::Access { input_index, mode });
                Cow::Owned(Effects::new(EffectClasses::NONE, accesses.collect()).unwrap())
            }
        }
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        match self {
            Self::Tmem(access) => access.render(formatter, indentation),
            Self::Quantization(QuantizationOperation::Nvfp4Quantize { global_scaling, scale_selection }) => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("global_scaling", format_args!("{global_scaling:?}"))?;
                    operation.field("scale_selection", format_args!("{scale_selection:?}"))
                })
            }
            Self::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(scale_selection)) => {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("scale_selection", format_args!("{scale_selection:?}")))
            }
            Self::Quantization(_) | Self::Atomic(_) | Self::WarpMma | Self::BlockScaledMatmul => {
                formatter.write_str(self.name())
            }
            Self::Trace { id } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| operation.field("id", id)),
            Self::Native(block) => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| operation.field("calls", format_args!("{:?}", block.calls()))),
            Self::Swizzle { bytes, inverse } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| {
                    operation.field("bytes", bytes)?;
                    operation.field("inverse", inverse)
                }),
            Self::Wgmma { accumulate } => OperationFormatter::new(formatter, indentation, self.name())?
                .bracketed(|operation| operation.field("accumulate", accumulate)),
            Self::Nvfp4 { tensor_scale } | Self::Nvfp4Sparse { tensor_scale } => {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("tensor_scale", tensor_scale))
            }
            Self::Exchange(Exchange { publish, receive }) => {
                OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
                    operation.field("publish", publish)?;
                    operation.field("receive", receive)
                })
            }
        }
    }
}

impl ReferenceAccessOperation for GpuOperation {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::Tmem(access) => access.input_count(),
            Self::Quantization(operation) => operation.base_input_count(),
            Self::Atomic(_) => 2,
            Self::Native(block) => block.input_count(),
            Self::Trace { .. } | Self::Swizzle { .. } => 1,
            Self::WarpMma => 3,
            Self::Wgmma { accumulate } => 2 + usize::from(*accumulate),
            Self::BlockScaledMatmul => 4,
            Self::Nvfp4 { tensor_scale } => 5 + usize::from(*tensor_scale),
            Self::Nvfp4Sparse { tensor_scale } => 6 + usize::from(*tensor_scale),
            Self::Exchange(Exchange { publish, receive }) => publish + receive,
        }
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        let reference = match self {
            Self::Tmem(access) => access.operation().reference_access_descriptor(input_index).is_some(),
            Self::Atomic(_) | Self::Trace { .. } => input_index == 0,
            Self::Exchange(_) => input_index < self.base_input_count(),
            Self::Quantization(_)
            | Self::Native(_)
            | Self::Swizzle { .. }
            | Self::WarpMma
            | Self::Wgmma { .. }
            | Self::BlockScaledMatmul
            | Self::Nvfp4 { .. }
            | Self::Nvfp4Sparse { .. } => false,
        };
        reference.then(|| {
            let count = self.base_input_count();
            ReferenceAccessDescriptor::new(&[], count..count)
        })
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        match self {
            Self::Tmem(access) => {
                access.operation().with_reference_access_transforms(input_index, transforms).map(|_| *self)
            }
            Self::Atomic(_) | Self::Trace { .. } if input_index == 0 && transforms.is_empty() => Ok(*self),
            Self::Atomic(_) | Self::Trace { .. } => Err(ProgramError::UnsupportedOperation {
                message: format!("`{}` requires a whole reference as its first input", self.name()),
            }),
            Self::Exchange(_) if input_index < self.base_input_count() && transforms.is_empty() => Ok(*self),
            Self::Exchange(_) => Err(ProgramError::UnsupportedOperation {
                message: "`mosaic_gpu.exchange` requires references to whole arrays".into(),
            }),
            _ => Err(ProgramError::UnsupportedOperation {
                message: format!("`{}` has no reference inputs", self.name()),
            }),
        }
    }
}

impl KernelExtension for GpuOperation {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        match self {
            Self::Tmem(access) => access.semantic_key(identity),
            Self::Quantization(operation) => {
                let mut key = format!("ryft-mosaic.gpu.operations.v1\0{}\0", operation.name()).into_bytes();
                // Preserve the four-over-six keys, including the empty suffix for a supplied maximum.
                match *operation {
                    QuantizationOperation::Nvfp4Quantize { global_scaling, scale_selection } => {
                        key.push(match (global_scaling, scale_selection) {
                            (Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::Six) => 4,
                            (Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix) => 2,
                            (Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::Six) => 5,
                            (Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::FourOverSix) => 3,
                        });
                    }
                    QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six) => key.push(4),
                    QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::FourOverSix)
                    | QuantizationOperation::Nvfp4Dequantize
                    | QuantizationOperation::Mxfp8Quantize
                    | QuantizationOperation::Mxfp8Dequantize => {}
                }
                Ok(key)
            }
            Self::Atomic(_) => Ok(format!("ryft-mosaic.gpu.operations.v1\0{}\0", self.name()).into_bytes()),
            Self::Trace { id } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0trace\0".to_vec();
                key.extend(id.to_le_bytes());
                Ok(key)
            }
            Self::Native(block) => Ok(block.semantic_key()),
            Self::Swizzle { bytes, inverse } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0swizzle\0".to_vec();
                key.extend([*bytes, u8::from(*inverse)]);
                Ok(key)
            }
            Self::WarpMma => Ok(b"ryft-mosaic.gpu.operations.v1\0warp_mma\0".to_vec()),
            Self::Wgmma { accumulate } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0wgmma\0".to_vec();
                key.push(u8::from(*accumulate));
                Ok(key)
            }
            Self::BlockScaledMatmul => Ok(b"ryft-mosaic.gpu.operations.v1\0block_scaled_matmul\0".to_vec()),
            Self::Nvfp4 { tensor_scale } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0nvfp4\0".to_vec();
                key.push(u8::from(*tensor_scale));
                Ok(key)
            }
            Self::Nvfp4Sparse { tensor_scale } => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0".to_vec();
                key.push(u8::from(*tensor_scale));
                Ok(key)
            }
            Self::Exchange(Exchange { publish, receive }) => {
                let mut key = b"ryft-mosaic.gpu.operations.v1\0exchange\0".to_vec();
                key.extend([publish, receive].into_iter().flat_map(|&count| (count as u64).to_le_bytes()));
                Ok(key)
            }
        }
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        match self {
            Self::Tmem(access) => access.operation().memory_semantics(),
            Self::Quantization(_)
            | Self::Atomic(_)
            | Self::Trace { .. }
            | Self::Native(_)
            | Self::Swizzle { .. }
            | Self::WarpMma
            | Self::Wgmma { .. }
            | Self::BlockScaledMatmul
            | Self::Nvfp4 { .. }
            | Self::Nvfp4Sparse { .. } => Ok(KernelExtensionMemorySemantics::Synchronous),
            Self::Exchange(_) => Ok(KernelExtensionMemorySemantics::Exchange),
        }
    }

    fn read_condition_input(&self) -> Option<usize> {
        match self {
            Self::Tmem(access) => access.operation().read_condition_input(),
            Self::Quantization(_)
            | Self::Atomic(_)
            | Self::Trace { .. }
            | Self::Native(_)
            | Self::Swizzle { .. }
            | Self::WarpMma
            | Self::Wgmma { .. }
            | Self::BlockScaledMatmul
            | Self::Nvfp4 { .. }
            | Self::Nvfp4Sparse { .. }
            | Self::Exchange(_) => None,
        }
    }

    fn reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
        match self {
            // The slice selects positions inside packed metadata. Both element and pair selectors occupy tiles
            // of 16 bytes per row. Only a whole copy can write them, so reserve every tile and check the index.
            Self::Tmem(access) if access.metadata_input() == Some(input_index) => {
                let index = access.reference_slice(input_index)?.index()?;
                Some(KernelReferenceSlice::new(3, 0, 16).with_index(KernelSliceIndex { stride: 0, ..index }))
            }
            Self::Tmem(access) => access.reference_slice(input_index),
            Self::Quantization(_)
            | Self::Atomic(_)
            | Self::Trace { .. }
            | Self::Native(_)
            | Self::Swizzle { .. }
            | Self::WarpMma
            | Self::Wgmma { .. }
            | Self::BlockScaledMatmul
            | Self::Nvfp4 { .. }
            | Self::Nvfp4Sparse { .. }
            | Self::Exchange(_) => None,
        }
    }

    fn replay_cost(&self) -> Option<usize> {
        // Interpretation evaluates each operation in one step. Native code has no host interpretation.
        match self {
            Self::Native(_) => None,
            _ => Some(1),
        }
    }
}

/// The partition of the references of a [peer exchange](GpuOperation::Exchange). Only
/// [explicit tracing](super::ExplicitKernel::exchange) supplies these counts, from the actual reference slices.
/// This keeps the effect list bounded by the number of references even when queried before type inference.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Exchange {
    /// Number of leading references whose current contents the group can read.
    publish: usize,

    /// Number of trailing references whose contents the group replaces completely.
    receive: usize,
}

impl Exchange {
    /// Returns the number of leading inputs that the exchange publishes to the group.
    #[cfg(feature = "xla")]
    pub(super) fn publish_count(self) -> usize {
        self.publish
    }
}

/// Elementwise update of an initialized global or scratch reference. Each element is a separate
/// [device-scoped atomic access](ReferenceAccessMode::AtomicAccumulate).
///
///   | Element Type               | Operations                       |
///   |----------------------------|----------------------------------|
///   | `I32`, `U32`, `I64`, `U64` | `Min`, `Max`, `And`, `Or`, `Xor` |
///   | `F16`, `BF16`              | `Add`, `Min`, `Max`              |
///
/// Floating-point updates use aligned pairs on complete global tiles with even row and block widths. Those updates
/// require a four-byte aligned buffer and PTX 8.1 or newer. Updates to the two elements can interleave. Other in-bounds
/// windows, scratch allocations and updates assigned to a [warp role](super::ExplicitKernel::warps) use individual
/// 16-bit accesses and require PTX 7.8 or newer. Each operation preserves subnormals. The extrema return the numeric
/// input when only one input is NaN and a NaN when both are NaNs. They order negative zero before positive zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOperation {
    /// Add two `F16` or `BF16` values, rounding once to nearest with ties to even. Use
    /// [`ReferenceAtomicAddUpdate`](ryft_core::ReferenceAtomicAddUpdate) for an `F32` scalar and
    /// [`tile_atomic_accumulate`](ryft_kernels::KernelContextExtension::tile_atomic_accumulate) for an `F32` or
    /// `U32` tile.
    Add,

    /// Keep the smaller value.
    Min,

    /// Keep the larger value.
    Max,

    /// Keep bits set in both values.
    And,

    /// Keep bits set in either value.
    Or,

    /// Keep bits set in exactly one value.
    Xor,
}

impl AtomicOperation {
    /// Updates the entire block mapped to `destination` or an initialized scratch allocation.
    ///
    /// Parallel programs can update overlapping blocks of a read-write parameter. Use an in-bounds mapping and the same
    /// atomic operation for every access to that parameter. For example, `AtomicOperation::Or.update(&flags, &bits)`
    /// combines flags from all programs that contribute to the same elements. A scratch allocation collects
    /// contributions within a program and can be read after the update.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the two inputs have incompatible types or staging fails. The compiler checks the
    /// mapping and the other accesses to the parameter.
    pub fn update<C>(self, destination: &Tracer<C>, value: &Tracer<C>) -> Result<(), ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        let operation = KernelOperation::Extension(GpuOperation::Atomic(self));
        destination.context().bind(operation, vec![], &[destination.clone(), value.clone()])?;
        Ok(())
    }
}

/// Checks the matrices of an `mma.sync` product. Only portable dots can fill a short fragment by repeating rows.
pub(super) fn supports_warp_mma(
    left: &ArrayType,
    right: &ArrayType,
    [left_axis, right_axis]: [usize; 2],
    allow_short_rows: bool,
) -> bool {
    if !matches!(left.data_type(), DataType::F16 | DataType::BF16)
        || right.data_type() != left.data_type()
        || left.rank() != 2
        || right.rank() != 2
    {
        return false;
    }

    let left = left.shape().dimensions();
    let right = right.shape().dimensions();
    let m = &left[1 - left_axis];
    let n = &right[1 - right_axis];
    let k = &left[left_axis];
    k == &right[right_axis]
        && m.value().is_some_and(|m| m > 0 && (m.is_multiple_of(16) || allow_short_rows && m < 16))
        && n.value().is_some_and(|n| n > 0 && n.is_multiple_of(8))
        && k.value().is_some_and(|k| k > 0 && k.is_multiple_of(16))
}

/// Infers the common result and accumulator type before target admission checks the warpgroup tile dimensions. The
/// result has the element type `accumulator` only if the instruction supports it for these inputs, so the caller must
/// compare the type of an initial accumulator with the result.
pub(super) fn wgmma_output_type(
    left: &ArrayType,
    right: &ArrayType,
    accumulator: Option<DataType>,
) -> Result<ArrayType, TypeError> {
    if left.rank() != 2 || right.rank() != 2 || !supports_product(left.data_type(), right.data_type()) {
        return Err(TypeError::invalid(
            "`mosaic_gpu.wgmma` requires two matrices with matching `i8`, `f16` or `bf16` types or any pair of \
             `f8e4m3fn` and `f8e5m2` types",
        ));
    }

    Ok(DotOperation::matmul()
        .with_accumulation_type(accumulation_type(left.data_type(), accumulator))
        .infer_output_types(&[left.clone(), right.clone()], &[])?
        .remove(0))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::ReferenceType;

    use crate::kernels::gpu::native::NativeIntrinsic;
    use crate::kernels::gpu::tmem::{Accumulation, TmemOperation, TmemSlice};

    use super::*;

    #[test]
    fn test_gpu_operation() {
        assert_eq!(GpuOperation::Atomic(AtomicOperation::And).to_string(), "mosaic_gpu.atomic_and");
        assert_eq!(GpuOperation::Trace { id: 17 }.to_string(), "mosaic_gpu.trace [id=17]");
        assert_eq!(GpuOperation::Tmem(TmemOperation::Wait.into()).to_string(), "mosaic_gpu.tmem.wait");

        let slice = TmemSlice::new(16, 16).unwrap().with_index(32, 2).unwrap();
        let load = GpuOperation::Tmem(TmemOperation::Load.with_slice(0, slice).unwrap());
        assert_eq!(load.to_string(), "mosaic_gpu.tmem.load [slice[0]=16..32 + 32 * input[1] in 0..2]");

        let quantize = QuantizationOperation::Nvfp4Quantize {
            global_scaling: Nvfp4GlobalScaling::PerSlice,
            scale_selection: Nvfp4ScaleSelection::FourOverSix,
        };
        assert_eq!(
            GpuOperation::Quantization(quantize).to_string(),
            "mosaic_gpu.nvfp4_quantize [global_scaling=PerSlice, scale_selection=FourOverSix]",
        );
        let supplied = QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six);
        assert_eq!(
            GpuOperation::Quantization(supplied).to_string(),
            "mosaic_gpu.nvfp4_quantize_with_maximum [scale_selection=Six]",
        );

        assert_eq!(
            GpuOperation::Swizzle { bytes: 64, inverse: true }.to_string(),
            "mosaic_gpu.swizzle [bytes=64, inverse=true]",
        );
        assert_eq!(GpuOperation::WarpMma.to_string(), "mosaic_gpu.warp_mma");
        assert_eq!(GpuOperation::Wgmma { accumulate: false }.name(), "mosaic_gpu.wgmma");
        assert_eq!(GpuOperation::Wgmma { accumulate: false }.to_string(), "mosaic_gpu.wgmma [accumulate=false]");
        assert_eq!(GpuOperation::Wgmma { accumulate: true }.to_string(), "mosaic_gpu.wgmma [accumulate=true]");
        assert_eq!(GpuOperation::BlockScaledMatmul.to_string(), "mosaic_gpu.block_scaled_matmul");
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.to_string(), "mosaic_gpu.nvfp4 [tensor_scale=false]");
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: true }.to_string(), "mosaic_gpu.nvfp4 [tensor_scale=true]");
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: false }.to_string(),
            "mosaic_gpu.nvfp4_sparse [tensor_scale=false]",
        );
        assert_eq!(GpuOperation::exchange(1, 2).unwrap().to_string(), "mosaic_gpu.exchange [publish=1, receive=2]");
    }

    #[test]
    fn test_gpu_operation_exchange() {
        assert_eq!(
            GpuOperation::exchange(0, 0),
            Err(TypeError::invalid("an exchange point requires at least one reference")),
        );
        assert_eq!(
            GpuOperation::exchange(usize::MAX, 1),
            Err(TypeError::invalid("the number of exchange references overflows `usize`")),
        );

        let operation = GpuOperation::exchange(1, 1).unwrap();
        let vector = ArrayType::new_static(DataType::U32, [2]);
        let reference = ArrayIrType::Reference(ReferenceType::new(vector.clone()));
        assert_eq!(operation.infer_output_types(&[reference.clone(), reference.clone()], &[]), Ok(vec![]));

        // Each reference access must name one whole array of the protocol, so an array value cannot stand in for it.
        for inputs in [vec![reference.clone()], vec![reference, ArrayIrType::Array(vector)]] {
            assert_eq!(
                operation.infer_output_types(&inputs, &[]),
                Err(TypeError::invalid("`mosaic_gpu.exchange` requires at least one array reference")),
            );
        }

        assert_eq!(
            operation.effects().reference_accesses().collect::<Vec<_>>(),
            [(0, ReferenceAccessMode::Read), (1, ReferenceAccessMode::Write)],
        );
        assert_eq!(operation.memory_semantics(), Ok(KernelExtensionMemorySemantics::Exchange));
        assert_eq!(operation.with_reference_access_transforms(1, vec![]), Ok(operation));
        assert_eq!(
            operation.with_reference_access_transforms(0, vec![ArrayReferenceTransform::Slice { axes: vec![] }]),
            Err(ProgramError::UnsupportedOperation {
                message: "`mosaic_gpu.exchange` requires references to whole arrays".into(),
            }),
        );

        let operation = GpuOperation::exchange(1, 2).unwrap();
        let GpuOperation::Exchange(exchange) = operation else { unreachable!() };
        assert_eq!(exchange.publish, 1);
        assert_ne!(
            operation.semantic_key(&mut |_| 0).unwrap(),
            GpuOperation::exchange(2, 1).unwrap().semantic_key(&mut |_| 0).unwrap(),
        );
    }

    #[test]
    fn test_gpu_operation_trace_type_inference() {
        let operation = GpuOperation::Trace { id: 1 };
        let buffer = ArrayType::new_static(DataType::U64, [1]);
        assert_eq!(operation.infer_output_types(&[ReferenceType::new(buffer.clone()).into()], &[]), Ok(vec![]));
        for input in [
            buffer.into(),
            ReferenceType::new(ArrayType::new_static(DataType::U64, [0])).into(),
            ReferenceType::new(ArrayType::new_static(DataType::U64, [2])).into(),
            ReferenceType::new(ArrayType::new_static(DataType::U64, [1, 3])).into(),
            ReferenceType::new(ArrayType::new_static(DataType::U32, [3])).into(),
        ] {
            assert_eq!(
                operation.infer_output_types(&[input], &[]),
                Err(TypeError::invalid(
                    "`mosaic_gpu.trace` requires a reference to a static `U64` vector of odd length"
                )),
            );
        }
    }

    #[test]
    fn test_gpu_operation_atomic_type_inference() {
        let operation = GpuOperation::Atomic(AtomicOperation::Min);
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let float = ArrayType::scalar(DataType::F32);
        assert_eq!(
            operation.infer_output_types(&[vector.clone().into(), vector.clone().into()], &[]),
            Err(TypeError::invalid("`mosaic_gpu.atomic_min` requires a reference and an array")),
        );
        for (destination, update) in [
            (vector.clone(), ArrayType::scalar(DataType::I32)),
            (vector.clone(), vector.with_data_type(DataType::U32)),
            (float.clone(), float),
        ] {
            let reference = ReferenceType::new(destination.clone());
            assert_eq!(
                operation.infer_output_types(&[reference.into(), update.clone().into()], &[]),
                Err(TypeError::invalid(format!(
                    "`mosaic_gpu.atomic_min` requires matching 32-bit or 64-bit integer, `F16` or `BF16` types but \
                     got `{destination}` and `{update}`",
                ))),
            );
        }

        for (operation, data_type, expected) in [
            (
                AtomicOperation::Add,
                DataType::I32,
                "`mosaic_gpu.atomic_add` requires matching `F16` or `BF16` types but got `i32[2]` and `i32[2]`",
            ),
            (
                AtomicOperation::Or,
                DataType::F16,
                "`mosaic_gpu.atomic_or` requires matching 32-bit or 64-bit integer types but got `f16[2]` and `f16[2]`",
            ),
        ] {
            let input = ArrayType::new_static(data_type, [2]);
            let inputs = [ReferenceType::new(input.clone()).into(), input.into()];
            assert_eq!(
                GpuOperation::Atomic(operation).infer_output_types(&inputs, &[]),
                Err(TypeError::invalid(expected)),
            );
        }
    }

    #[test]
    fn test_gpu_operation_swizzle_type_inference() {
        for (shape, bytes) in [([8, 64], 48), ([7, 64], 128), ([8, 63], 32), ([8, 0], 16)] {
            let operation = GpuOperation::Swizzle { bytes, inverse: false };
            let input = ArrayType::new_static(DataType::BF16, shape);
            assert_eq!(
                operation.infer_output_types(&[ArrayIrType::Array(input.clone())], &[]),
                Err(TypeError::invalid(format!(
                    "`mosaic_gpu.swizzle` requires a non-empty matrix of complete 8-row tiles with 16, 32, 64 or \
                     128 bytes per tile row but got `{input}` with {bytes} bytes",
                ))),
            );
        }
    }

    #[test]
    fn test_gpu_operation_warp_mma_type_inference() {
        let operation = GpuOperation::WarpMma;
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [32, 8])),
        ];
        assert_eq!(operation.infer_output_types(&inputs, &[]), Ok(vec![inputs[0].clone()]));
        let halves = [
            inputs[0].clone(),
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [32, 8])),
        ];
        assert_eq!(operation.infer_output_types(&halves, &[]), Ok(vec![inputs[0].clone()]));
        assert_eq!(
            operation.infer_output_types(&inputs[1..], &[]),
            Err(TypeError::invalid("`mosaic_gpu.warp_mma` requires three array inputs")),
        );

        for (data_types, rows, width) in [
            ([DataType::F16, DataType::BF16], 16, 32),
            ([DataType::F32; 2], 16, 32),
            ([DataType::BF16; 2], 16, 24),
            ([DataType::BF16; 2], 4, 32),
        ] {
            let left = ArrayIrType::Array(ArrayType::new_static(data_types[0], [rows, width]));
            let right = ArrayIrType::Array(ArrayType::new_static(data_types[1], [width, 8]));
            assert_eq!(
                operation.infer_output_types(&[inputs[0].clone(), left, right], &[]),
                Err(TypeError::invalid(
                    "`mosaic_gpu.warp_mma` requires two `f16` or two `bf16` matrices [M, K] and [K, N] with positive \
                     M, N and K divisible by 16, 8 and 16 respectively",
                )),
            );
        }

        for accumulator in
            [ArrayType::new_static(DataType::F32, [16, 16]), ArrayType::new_static(DataType::BF16, [16, 8])]
        {
            inputs[0] = ArrayIrType::Array(accumulator.clone());
            assert_eq!(
                operation.infer_output_types(&inputs, &[]),
                Err(TypeError::invalid(format!(
                    "`mosaic_gpu.warp_mma` requires an accumulator of type `{}` but got `{accumulator}`",
                    ArrayType::new_static(DataType::F32, [16, 8]),
                ))),
            );
        }
    }

    #[test]
    fn test_gpu_operation_wgmma_type_inference() {
        let operation = GpuOperation::Wgmma { accumulate: false };
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [64, 16])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F16, [16, 8])),
        ];
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [64, 8]))]),
        );
        let integers = [[64, 32], [32, 8]].map(|shape| ArrayIrType::Array(ArrayType::new_static(DataType::I8, shape)));
        assert_eq!(
            operation.infer_output_types(&integers, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::I32, [64, 8]))]),
        );
        assert_eq!(
            operation.infer_output_types(&inputs[..1], &[]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` requires two array inputs")),
        );

        let region = RegionInterface::new(vec![], vec![], EffectClasses::NONE);
        assert_eq!(
            operation.infer_output_types(&inputs, &[region]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` does not accept regions")),
        );

        for (left, right) in [
            (DataType::I8, DataType::U8),
            (DataType::U8, DataType::U8),
            (DataType::F16, DataType::BF16),
            (DataType::F8E4M3FN, DataType::F16),
            (DataType::F8E5M2, DataType::F8E4M3FNUZ),
            (DataType::F32, DataType::F32),
        ] {
            inputs[0] = ArrayIrType::Array(ArrayType::new_static(left, [64, 16]));
            inputs[1] = ArrayIrType::Array(ArrayType::new_static(right, [16, 8]));
            assert_eq!(
                operation.infer_output_types(&inputs, &[]),
                Err(TypeError::invalid(
                    "`mosaic_gpu.wgmma` requires two matrices with matching `i8`, `f16` or `bf16` types or any pair of \
                     `f8e4m3fn` and `f8e5m2` types",
                )),
            );
        }
    }

    #[test]
    fn test_gpu_operation_wgmma_accumulate_type_inference() {
        let operation = GpuOperation::Wgmma { accumulate: true };
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [64, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [64, 16])),
            ArrayIrType::Array(ArrayType::new_static(DataType::BF16, [16, 8])),
        ];
        assert_eq!(operation.infer_output_types(&inputs, &[]), Ok(vec![inputs[0].clone()]));
        assert_eq!(
            operation.infer_output_types(&inputs[1..], &[]),
            Err(TypeError::invalid("`mosaic_gpu.wgmma` requires three array inputs")),
        );

        for accumulator in
            [ArrayType::new_static(DataType::BF16, [64, 8]), ArrayType::new_static(DataType::F32, [64, 16])]
        {
            inputs[0] = ArrayIrType::Array(accumulator.clone());
            assert_eq!(
                operation.infer_output_types(&inputs, &[]),
                Err(TypeError::invalid(format!(
                    "`mosaic_gpu.wgmma` requires an accumulator of type `f32[64, 8]` but got `{accumulator}`",
                ))),
            );
        }

        // Only `F16` and FP8 inputs can choose between two accumulator types.
        for (input, accumulator, expected) in [
            (DataType::F16, DataType::F16, DataType::F16),
            (DataType::F16, DataType::F32, DataType::F32),
            (DataType::F16, DataType::BF16, DataType::F32),
            (DataType::BF16, DataType::F16, DataType::F32),
            (DataType::I8, DataType::I32, DataType::I32),
            (DataType::I8, DataType::F32, DataType::I32),
            (DataType::F8E4M3FN, DataType::F16, DataType::F16),
            (DataType::F8E5M2, DataType::F16, DataType::F16),
            (DataType::F8E5M2, DataType::F32, DataType::F32),
            (DataType::F8E5M2, DataType::I32, DataType::F32),
        ] {
            let inputs = [(accumulator, [64, 8]), (input, [64, 32]), (input, [32, 8])]
                .map(|(data_type, shape)| ArrayIrType::Array(ArrayType::new_static(data_type, shape)));
            let result = if accumulator == expected {
                Ok(vec![inputs[0].clone()])
            } else {
                Err(TypeError::invalid(format!(
                    "`mosaic_gpu.wgmma` requires an accumulator of type `{expected}[64, 8]` but got `{}`",
                    inputs[0],
                )))
            };
            assert_eq!(operation.infer_output_types(&inputs, &[]), result);
        }
    }

    #[test]
    fn test_gpu_operation_block_scaled_matmul_type_inference() {
        let operation = GpuOperation::BlockScaledMatmul;
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [256, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [64, 512])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [256, 2])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [512, 2])),
        ];
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [256, 512]))]),
        );
        assert_eq!(
            operation.infer_output_types(&inputs[..3], &[]),
            Err(TypeError::invalid("`mosaic_gpu.block_scaled_matmul` requires four array inputs")),
        );

        // The right scales are transposed even when the elements are in contraction-major order.
        inputs[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [2, 512]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f8e4m3fn[256, 64]`, \
                 `f8e4m3fn[64, 512]`, `f8e8m0fnu[256, 2]` and `f8e8m0fnu[2, 512]`",
            )),
        );

        // Only the explicit tensor memory products accept other numbers of columns.
        inputs[1] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [64, 48]));
        inputs[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [48, 2]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f8e4m3fn[256, 64]`, \
                 `f8e4m3fn[64, 48]`, `f8e8m0fnu[256, 2]` and `f8e8m0fnu[48, 2]`",
            )),
        );

        // The same is true of `F8E5M2` elements and power-of-two scales of packed inputs.
        inputs[1] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E5M2, [64, 512]));
        inputs[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [512, 2]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f8e4m3fn[256, 64]`, \
                 `f8e5m2[64, 512]`, `f8e8m0fnu[256, 2]` and `f8e8m0fnu[512, 2]`",
            )),
        );

        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [128, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [32, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [128, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [32, 8])),
        ];
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Ok(vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [128, 32]))]),
        );

        let mut powers = inputs.clone();
        powers[2] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [128, 8]));
        powers[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E8M0FNU, [32, 8]));
        assert_eq!(
            operation.infer_output_types(&powers, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `u8[128, 64]`, `u8[32, 64]`, \
                 `f8e8m0fnu[128, 8]` and `f8e8m0fnu[32, 8]`",
            )),
        );

        // Only explicit tensor memory products can choose 32 elements per scale.
        let mut longer = inputs.clone();
        longer[2] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [128, 4]));
        longer[3] = ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [32, 4]));
        assert_eq!(
            operation.infer_output_types(&longer, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `u8[128, 64]`, `u8[32, 64]`, \
                 `f8e4m3fn[128, 4]` and `f8e4m3fn[32, 4]`",
            )),
        );

        // A logical four-bit element cannot stand in for a packed pair.
        inputs[0] = ArrayIrType::Array(ArrayType::new_static(DataType::F4E2M1FN, [128, 64]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.block_scaled_matmul` requires matching `MXFP8` or packed `NVFP4` tiles and scales \
                 with 128 or 256 rows and a power of two in [32, 512] columns but got `f4e2m1fn[128, 64]`, \
                 `u8[32, 64]`, `f8e4m3fn[128, 8]` and `f8e4m3fn[32, 8]`",
            )),
        );
    }

    #[test]
    fn test_gpu_operation_nvfp4_type_inference() {
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [8, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [16, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])),
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
        ];
        let operation = GpuOperation::Nvfp4 { tensor_scale: false };
        let scaled = GpuOperation::Nvfp4 { tensor_scale: true };
        assert_eq!(operation.infer_output_types(&inputs[..5], &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(scaled.infer_output_types(&inputs, &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(
            operation.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` expects 5 inputs but got 6")),
        );
        assert_eq!(
            scaled.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` expects 6 inputs but got 5")),
        );

        inputs[5] = ArrayIrType::Array(ArrayType::scalar(DataType::F64));
        assert_eq!(
            scaled.infer_output_types(&inputs, &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` tensor scale must be a scalar `f32` array")),
        );

        inputs[3] = ReferenceType::new(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` requires array inputs")),
        );
        inputs[3] = ArrayType::new_static(DataType::F8E4M3FN, [32]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` requires static rank-2 matrix inputs")),
        );
        inputs[3] = ArrayType::new_static(DataType::F32, [8, 4]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid(
                "`mosaic_gpu.nvfp4` requires packed `u8` inputs, `f8e4m3fn` scales and an `f32` addend",
            )),
        );
        inputs[3] = ArrayType::new_static(DataType::F8E4M3FN, [8, 2]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..5], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4` input, scale and addend shapes are incompatible")),
        );
    }

    #[test]
    fn test_gpu_operation_nvfp4_sparse_type_inference() {
        let mut inputs = [
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 32])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [8, 64])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [16, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [8, 4])),
            ArrayIrType::Array(ArrayType::new_static(DataType::F32, [16, 8])),
            ArrayIrType::Array(ArrayType::new_static(DataType::U8, [16, 16])),
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
        ];
        let operation = GpuOperation::Nvfp4Sparse { tensor_scale: false };
        let scaled = GpuOperation::Nvfp4Sparse { tensor_scale: true };
        assert_eq!(operation.infer_output_types(&inputs[..6], &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(scaled.infer_output_types(&inputs, &[]), Ok(vec![inputs[4].clone()]));
        assert_eq!(
            scaled.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` expects 7 inputs but got 6")),
        );

        inputs[5] = ArrayType::new_static(DataType::I32, [16, 16]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must be a `u8` array")),
        );
        inputs[5] = ArrayType::new_static(DataType::U8, [16, 8]).into();
        assert_eq!(
            operation.infer_output_types(&inputs[..6], &[]),
            Err(TypeError::invalid("`mosaic_gpu.nvfp4_sparse` metadata must have shape `[M, K / 8]`")),
        );
    }

    #[test]
    fn test_gpu_operation_effects() {
        assert_eq!(
            GpuOperation::Atomic(AtomicOperation::And).effects().reference_accesses().collect::<Vec<_>>(),
            vec![(0, ReferenceAccessMode::AtomicAccumulate)],
        );
        assert_eq!(
            GpuOperation::Trace { id: 0 }.effects().reference_accesses().collect::<Vec<_>>(),
            vec![(0, ReferenceAccessMode::ReadWrite)],
        );
        assert_eq!(GpuOperation::Tmem(TmemOperation::Release.into()).effects(), TmemOperation::Release.effects());
        assert_eq!(GpuOperation::WarpMma.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::Wgmma { accumulate: true }.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::BlockScaledMatmul.effects().as_ref(), Effects::empty());
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.effects().as_ref(), Effects::empty());
        assert_eq!(
            GpuOperation::Nvfp4Sparse { tensor_scale: false }.effects().classes(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_gpu_operation_base_input_count() {
        assert_eq!(GpuOperation::Atomic(AtomicOperation::Or).base_input_count(), 2);
        assert_eq!(GpuOperation::Tmem(TmemOperation::CopyScales.into()).base_input_count(), 2);
        assert_eq!(GpuOperation::WarpMma.base_input_count(), 3);
        assert_eq!(GpuOperation::Wgmma { accumulate: false }.base_input_count(), 2);
        assert_eq!(GpuOperation::Wgmma { accumulate: true }.base_input_count(), 3);
        assert_eq!(GpuOperation::BlockScaledMatmul.base_input_count(), 4);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.base_input_count(), 5);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: true }.base_input_count(), 6);
        assert_eq!(GpuOperation::Nvfp4Sparse { tensor_scale: false }.base_input_count(), 6);
        assert_eq!(GpuOperation::Nvfp4Sparse { tensor_scale: true }.base_input_count(), 7);
    }

    #[test]
    fn test_gpu_operation_reference_access_descriptor() {
        let atomic = GpuOperation::Atomic(AtomicOperation::Max);
        assert_eq!(atomic.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(&[], 2..2)));
        assert_eq!(atomic.reference_access_descriptor(1), None);
        let trace = GpuOperation::Trace { id: 0 };
        assert_eq!(trace.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(&[], 1..1)));
        assert_eq!(trace.reference_access_descriptor(1), None);
        assert_eq!(
            GpuOperation::Tmem(TmemOperation::CopyScales.into()).reference_access_descriptor(1),
            Some(ReferenceAccessDescriptor::new(&[], 2..2)),
        );
        assert_eq!(GpuOperation::Wgmma { accumulate: true }.reference_access_descriptor(0), None);
        assert_eq!(GpuOperation::Nvfp4 { tensor_scale: false }.reference_access_descriptor(4), None);
    }

    #[test]
    fn test_gpu_operation_with_reference_access_transforms() {
        let atomic = GpuOperation::Atomic(AtomicOperation::Xor);
        assert_eq!(atomic.with_reference_access_transforms(0, vec![]), Ok(atomic));
        assert_eq!(
            atomic.with_reference_access_transforms(0, vec![ArrayReferenceTransform::Slice { axes: vec![] }]),
            Err(ProgramError::UnsupportedOperation {
                message: "`mosaic_gpu.atomic_xor` requires a whole reference as its first input".into(),
            }),
        );

        let copy = GpuOperation::Tmem(TmemOperation::CopyScales.into());
        assert_eq!(copy.with_reference_access_transforms(1, vec![]), Ok(copy));
        let slice = TmemSlice::new(4, 4).unwrap();
        let access = GpuOperation::Tmem(TmemOperation::CopyScales.with_slice(1, slice).unwrap());
        assert_eq!(access.with_reference_access_transforms(1, vec![]), Ok(access));
        assert_eq!(
            access.with_reference_access_transforms(1, vec![ArrayReferenceTransform::Slice { axes: vec![] }]),
            Err(ProgramError::UnsupportedOperation {
                message: "tensor memory operations require whole references".to_owned(),
            }),
        );

        assert_eq!(
            GpuOperation::Wgmma { accumulate: true }.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation {
                message: "`mosaic_gpu.wgmma` has no reference inputs".to_owned(),
            }),
        );
    }

    #[test]
    fn test_gpu_operation_semantic_key() {
        let cases: &[(GpuOperation, &[u8])] = &[
            (GpuOperation::Trace { id: 0x12345678 }, b"ryft-mosaic.gpu.operations.v1\0trace\0\x78\x56\x34\x12"),
            (GpuOperation::Atomic(AtomicOperation::Add), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_add\0"),
            (GpuOperation::Atomic(AtomicOperation::Min), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_min\0"),
            (GpuOperation::Atomic(AtomicOperation::Max), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_max\0"),
            (GpuOperation::Atomic(AtomicOperation::And), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_and\0"),
            (GpuOperation::Atomic(AtomicOperation::Or), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_or\0"),
            (GpuOperation::Atomic(AtomicOperation::Xor), b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.atomic_xor\0"),
            (GpuOperation::Tmem(TmemOperation::Commit.into()), b"ryft-mosaic.gpu.tmem.v1\0\x02"),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerSlice,
                    scale_selection: Nvfp4ScaleSelection::FourOverSix,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x02",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerGroup,
                    scale_selection: Nvfp4ScaleSelection::FourOverSix,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x03",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerSlice,
                    scale_selection: Nvfp4ScaleSelection::Six,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x04",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize {
                    global_scaling: Nvfp4GlobalScaling::PerGroup,
                    scale_selection: Nvfp4ScaleSelection::Six,
                }),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize\0\x05",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(
                    Nvfp4ScaleSelection::FourOverSix,
                )),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize_with_maximum\0",
            ),
            (
                GpuOperation::Quantization(QuantizationOperation::Nvfp4QuantizeWithMaximum(Nvfp4ScaleSelection::Six)),
                b"ryft-mosaic.gpu.operations.v1\0mosaic_gpu.nvfp4_quantize_with_maximum\0\x04",
            ),
            (GpuOperation::Swizzle { bytes: 32, inverse: false }, b"ryft-mosaic.gpu.operations.v1\0swizzle\0\x20\0"),
            (GpuOperation::Swizzle { bytes: 64, inverse: true }, b"ryft-mosaic.gpu.operations.v1\0swizzle\0\x40\x01"),
            (GpuOperation::WarpMma, b"ryft-mosaic.gpu.operations.v1\0warp_mma\0"),
            (GpuOperation::Wgmma { accumulate: false }, b"ryft-mosaic.gpu.operations.v1\0wgmma\0\0"),
            (GpuOperation::Wgmma { accumulate: true }, b"ryft-mosaic.gpu.operations.v1\0wgmma\0\x01"),
            (GpuOperation::BlockScaledMatmul, b"ryft-mosaic.gpu.operations.v1\0block_scaled_matmul\0"),
            (GpuOperation::Nvfp4 { tensor_scale: false }, b"ryft-mosaic.gpu.operations.v1\0nvfp4\0\0"),
            (GpuOperation::Nvfp4 { tensor_scale: true }, b"ryft-mosaic.gpu.operations.v1\0nvfp4\0\x01"),
            (GpuOperation::Nvfp4Sparse { tensor_scale: false }, b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0\0"),
            (GpuOperation::Nvfp4Sparse { tensor_scale: true }, b"ryft-mosaic.gpu.operations.v1\0nvfp4_sparse\0\x01"),
        ];
        for &(operation, expected) in cases {
            assert_eq!(operation.semantic_key(&mut |_| 0), Ok(expected.to_vec()));
        }
    }

    #[test]
    fn test_gpu_operation_memory_semantics() {
        assert_eq!(
            GpuOperation::Tmem(TmemOperation::Commit.into()).memory_semantics(),
            TmemOperation::Commit.memory_semantics(),
        );
        for operation in [
            GpuOperation::Atomic(AtomicOperation::Max),
            GpuOperation::Trace { id: 0 },
            GpuOperation::WarpMma,
            GpuOperation::Wgmma { accumulate: false },
            GpuOperation::BlockScaledMatmul,
            GpuOperation::Nvfp4 { tensor_scale: false },
            GpuOperation::Nvfp4Sparse { tensor_scale: false },
        ] {
            assert_eq!(operation.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        }
    }

    #[test]
    fn test_gpu_operation_read_condition_input() {
        let product = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
        let slice = TmemSlice::new(0, 32).unwrap().with_index(32, 2).unwrap();
        let access = GpuOperation::Tmem(product.with_slice(2, slice).unwrap());
        assert_eq!(GpuOperation::Tmem(product.into()).read_condition_input(), Some(3));
        assert_eq!(access.read_condition_input(), Some(3));
        assert_eq!(GpuOperation::Wgmma { accumulate: true }.read_condition_input(), None);
    }

    #[test]
    fn test_gpu_operation_reference_slice() {
        let product = TmemOperation::MmaBlockScaled { accumulate: true.into(), left_in_tmem: true };
        let left = TmemSlice::new(0, 128).unwrap().with_index(128, 2).unwrap();
        let left_scales = TmemSlice::new(4, 4).unwrap();
        let right_scales = TmemSlice::new(0, 4).unwrap().with_index(4, 2).unwrap();
        let destination = TmemSlice::new(0, 32).unwrap().with_index(32, 3).unwrap();
        let access = product.with_slice(4, destination).unwrap().with_slice(3, right_scales).unwrap();
        let access = access.with_slice(2, left_scales).unwrap().with_slice(0, left).unwrap();
        let operation = GpuOperation::Tmem(access);

        // Index inputs follow ordinary inputs in reference order even when slices were added in reverse.
        assert_eq!(operation.base_input_count(), 8);
        assert_eq!(
            operation.reference_slice(0),
            Some(KernelReferenceSlice::new(1, 0, 128).with_index(KernelSliceIndex { input: 5, stride: 128, count: 2 }))
        );
        assert_eq!(operation.reference_slice(1), None);
        assert_eq!(operation.reference_slice(2), Some(KernelReferenceSlice::new(1, 4, 4)));
        assert_eq!(
            operation.reference_slice(3),
            Some(KernelReferenceSlice::new(1, 0, 4).with_index(KernelSliceIndex { input: 6, stride: 4, count: 2 }))
        );
        assert_eq!(
            operation.reference_slice(4),
            Some(KernelReferenceSlice::new(1, 0, 32).with_index(KernelSliceIndex { input: 7, stride: 32, count: 3 }))
        );
        assert_eq!(operation.reference_slice(5), None);
        assert_eq!(GpuOperation::Tmem(product.into()).reference_slice(4), None);

        // Slices retain the product's reference modes and completion token without adding reference transforms.
        assert_eq!(operation.effects(), product.effects());
        assert_eq!(operation.memory_semantics(), product.memory_semantics());
        assert_eq!(operation.reference_access_descriptor(4), Some(ReferenceAccessDescriptor::new(&[], 8..8)));
        assert_eq!(operation.reference_access_descriptor(5), None);
    }

    #[test]
    fn test_gpu_operation_replay_cost() {
        const CALLS: &[NativeIntrinsic] = &[NativeIntrinsic::new("llvm.nvvm.ex2.approx.ftz", &[0])];
        // SAFETY: This is a pure unary `F32` intrinsic, and the test never compiles it.
        let native = unsafe { NativeBlock::new(1, CALLS) }.unwrap();
        assert_eq!(GpuOperation::Native(native).replay_cost(), None);
        for operation in [
            GpuOperation::Tmem(TmemOperation::Commit.into()),
            GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize),
            GpuOperation::Atomic(AtomicOperation::Or),
            GpuOperation::Wgmma { accumulate: true },
        ] {
            assert_eq!(operation.replay_cost(), Some(1));
        }
    }
}
