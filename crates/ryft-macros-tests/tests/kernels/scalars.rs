//! Lifting static kernel metadata into the staged program.

use indoc::indoc;
use pretty_assertions::assert_eq;
use ryft_core::{
    Array, ArrayIrValue, ArrayType, Context, DataType, DimensionBounds, DimensionVariable, ProgramError,
    ReferenceWrite, Shape, TypeError, bf16,
};
use ryft_kernels::{KernelDefinition, KernelError};
use ryft_macros::kernel;

const PAGE_SIZE: usize = 4;

/// Returns the number of pages needed to hold the last axis, including the partially filled page.
#[kernel(crate = "kernels_alias")]
fn page_count(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = U32, shape = [])] output: &mut Array,
) {
    output.store(scalar::<u32>(input.shape()[1].div_ceil(self::PAGE_SIZE)));
}

#[test]
fn test_kernel_scalar() {
    for (columns, count) in [(0, 0u32), (1, 1), (4, 1), (9, 3)] {
        let input = Array::matrix(2, columns, vec![1f32; 2 * columns]).unwrap();
        assert_eq!(page_count(&input), Ok(Array::scalar(count).unwrap()));
    }

    let generated = page_count::definition(&ArrayType::new_static(DataType::F32, [2, 9])).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let pages = references[1].context().lift(ArrayIrValue::Array(Array::scalar(3u32)?))?;
        references[1].write(&pages)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
    assert_eq!(
        generated.body().to_string(),
        indoc! {"
            lambda %0:ref<f32[2, 9]>, %1:ref<u32[]> .
            let %2:u32[] = const 3
                () = reference_write %1 %2
            in ()"
        },
    );
    generated.verify().unwrap();
}

#[test]
fn test_kernel_scalar_in_nested_regions() {
    /// The input shape stays available inside a loop and a condition, where the input binding is a reference.
    #[kernel(crate = "kernels_alias")]
    fn pages(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut count = scalar::<i32>(0);
        for index in 0..2 {
            if index == 1 {
                count += scalar::<i32>((input.shape()[0] + PAGE_SIZE - 1) / PAGE_SIZE);
            }
        }
        output.store(count);
    }

    assert_eq!(pages(&Array::vector(vec![2i32; 9]).unwrap()), Ok(Array::scalar(3i32).unwrap()));
}

#[test]
fn test_kernel_scalar_conversion() {
    /// Rounds a static size to the nearest representable `bf16` and keeps the same integer exactly in `u32`.
    #[kernel(crate = "kernels_alias")]
    fn convert(
        #[output(data_type = BF16, shape = [])] rounded: &mut Array,
        #[output(data_type = U32, shape = [])] exact: &mut Array,
    ) {
        rounded.store(scalar::<bf16>(257));
        exact.store(scalar::<u32>(257));
    }

    assert_eq!(convert::<Array>(), Ok((Array::scalar(bf16::from_f32(256.0)).unwrap(), Array::scalar(257u32).unwrap())));
}

#[test]
fn test_kernel_scalar_narrowing() {
    /// An extent can fit in `usize` but exceed the range of the requested element type.
    #[kernel(crate = "kernels_alias")]
    fn size(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = U8, shape = [])] output: &mut Array,
    ) {
        output.store(scalar::<u8>(input.shape()[0]));
    }

    let input = Array::vector(vec![0f32; 255]).unwrap();
    assert_eq!(size(&input), Ok(Array::scalar(255u8).unwrap()));
    assert_eq!(
        size::definition(&ArrayType::new_static(DataType::F32, [256])).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel literal `256` is out of range for the element data type `u8`",
        )))),
    );
}

#[test]
fn test_kernel_scalar_checked_arithmetic() {
    /// Each input size selects a different failure of the checked expression during tracing.
    #[kernel(crate = "kernels_alias")]
    fn ratio(
        #[input(data_type = U32, rank = 2)] input: &Array,
        #[output(data_type = U64, shape = [])] output: &mut Array,
    ) {
        output.store(scalar::<u64>((usize::MAX + input.shape()[0]) / input.shape()[1]));
    }

    let definition = |shape| ratio::definition(&ArrayType::new_static(DataType::U32, shape)).map(|_| ());
    let overflow = TypeError::invalid(format!("kernel shape metadata arithmetic `{} + 1` overflows", usize::MAX));
    assert_eq!(definition([1, 0]), Err(KernelError::Program(ProgramError::custom(KernelError::Type(overflow)))));
    let division = TypeError::invalid(format!("kernel shape metadata arithmetic `{} / 0` divides by zero", usize::MAX));
    assert_eq!(definition([0, 0]), Err(KernelError::Program(ProgramError::custom(KernelError::Type(division)))));
}

#[test]
fn test_kernel_scalar_requires_static_shape() {
    // The call validates whole array parameters before it traces the body that reads the extent.
    let columns = DimensionVariable::new("columns", DimensionBounds::unbounded());
    let input = ArrayType::new(DataType::F32, Shape::new(vec![2usize.into(), columns.into()]));
    assert_eq!(
        page_count::definition(&input).map(|_| ()),
        Err(KernelError::Type(TypeError::invalid("whole array kernel parameters require a static shape"))),
    );
}
