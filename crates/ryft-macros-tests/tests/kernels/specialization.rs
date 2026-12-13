//! Specialization of kernel definitions and their portable callables by element type and static size.

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, ArrayElement, ArrayType, DIMENSION_FROM_SCALAR_OPERATION_NAME, DataType, ProgramError, TypeError, Typed,
    bf16,
};
use ryft_kernels::KernelError;
use ryft_macros::kernel;

/// Uses a shared input type and a separate accumulation type, with a static tile size on all three axes.
#[kernel(crate = "kernels_alias", requires = left.shape()[1] == right.shape()[0])]
fn matmul<T: self::ArrayElement, const BLOCK: usize, Accumulator>(
    #[input(data_type = T, rank = 2)] left: &Array,
    #[input(data_type = T, rank = 2)] right: &Array,
    #[output(
        data_type = Accumulator,
        shape = [left.shape()[0], right.shape()[1]],
        tile = [BLOCK, BLOCK],
        boundary = masked,
    )]
    output: &mut Array,
) where
    Accumulator: core_alias::ArrayElement,
{
    let [row, column] = output.tile_index();
    let left_tiles = left.tiles([BLOCK, BLOCK]).pad(0.0);
    let right_tiles = right.tiles([BLOCK, BLOCK]).pad(0.0);
    let mut accumulator = zeros::<Accumulator>([BLOCK, BLOCK]);
    for depth in 0..left.shape()[1].div_ceil(BLOCK) {
        accumulator += left_tiles.load([row, depth]).dot::<Accumulator>(right_tiles.load([depth, column]));
    }
    output.store(accumulator);
}

/// Generates concrete references with the same arithmetic and independently specified metadata.
macro_rules! concrete_matmul {
    // The source uses literal extents and a concrete input data type throughout.
    ($name:ident, $element:ident, $block:literal) => {
        /// Accumulates a 3 by 2 product in single precision.
        #[kernel(crate = "kernels_alias", requires = left.shape()[1] == right.shape()[0])]
        fn $name(
            #[input(data_type = $element, rank = 2)] left: &Array,
            #[input(data_type = $element, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [3, 2], tile = [$block, $block], boundary = masked)] output: &mut Array,
        ) {
            let [row, column] = output.tile_index();
            let left_tiles = left.tiles([$block, $block]).pad(0.0);
            let right_tiles = right.tiles([$block, $block]).pad(0.0);
            let mut accumulator = zeros::<f32>([$block, $block]);
            for depth in 0..left.shape()[1].div_ceil($block) {
                accumulator += left_tiles.load([row, depth]).dot::<f32>(right_tiles.load([depth, column]));
            }
            output.store(accumulator);
        }
    };
}

concrete_matmul!(small, F32, 2);
concrete_matmul!(large, F32, 4);
concrete_matmul!(mixed, BF16, 2);

/// Applies a static block offset to an input with a partial final window.
#[kernel(
    crate = "kernels_alias",
    grid(i = input.shape()[0].div_ceil(BLOCK)),
    requires = input.shape()[0] >= BLOCK,
)]
fn shift<const BLOCK: usize, T: ArrayElement>(
    #[input(data_type = T, rank = 1, block = [BLOCK], start = [i * BLOCK], boundary = masked)] input: &Array,
    #[output(data_type = T, shape = [input.shape()[0]], block = [BLOCK], index = [i], boundary = masked)]
    output: &mut Array,
) {
    output.store(input.load_or(0) + scalar::<T>(BLOCK));
}

/// Checks that a relative trait path in a `where` clause resolves in the caller's module.
mod nested {
    use ryft_macros::kernel;

    /// Copies one selected block into the state.
    #[kernel(crate = "kernels_alias", grid(i = 1))]
    pub(super) fn gather<T, Index: super::ArrayElement, const WIDTH: usize>(
        #[prefetch(data_type = Index)] offset: &Array,
        #[input(data_type = T, rank = 1, block = [WIDTH], index = [offset])] input: &Array,
        #[inout(data_type = T, rank = 1)] state: &mut Array,
    ) where
        T: super::ArrayElement,
    {
        state.store(input.load());
    }
}

#[test]
fn test_kernel_specialized_matmul() {
    type Element = f32;
    let left = Array::matrix(3, 3, vec![1f32, 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let right = Array::matrix(3, 2, vec![1f32, 2., 3., 4., 5., 6.]).unwrap();
    let product = Array::matrix(3, 2, vec![22f32, 28., 49., 64., 76., 100.]).unwrap();
    assert_eq!(matmul::<Element, 2, f32, _>(&left, &right), Ok(product.clone()));
    assert_eq!(matmul::<f32, 4, f32, _>(&left, &right), Ok(product.clone()));
    assert_eq!(small(&left, &right), Ok(product.clone()));
    assert_eq!(large(&left, &right), Ok(product.clone()));

    let small_product = matmul::definition::<f32, 2, f32>(&left.r#type(), &right.r#type()).unwrap();
    let large_product = matmul::definition::<f32, 4, f32>(&left.r#type(), &right.r#type()).unwrap();
    small_product.verify().unwrap();
    large_product.verify().unwrap();
    let small_key = small_product.semantic_key().unwrap();
    let large_key = large_product.semantic_key().unwrap();
    assert_eq!(small_key, small::definition(&left.r#type(), &right.r#type()).unwrap().semantic_key().unwrap());
    assert_eq!(large_key, large::definition(&left.r#type(), &right.r#type()).unwrap().semantic_key().unwrap());
    assert_ne!(small_key, large_key);

    // Changing the input type leaves the accumulator and the result in single precision.
    let left = left.converted_to(DataType::BF16).unwrap();
    let right = right.converted_to(DataType::BF16).unwrap();
    assert_eq!(matmul::<bf16, 2, f32, _>(&left, &right), Ok(product.clone()));
    assert_eq!(matmul::<bf16, 4, f32, _>(&left, &right), Ok(product.clone()));
    assert_eq!(mixed(&left, &right), Ok(product.clone()));
    let generated = matmul::definition::<bf16, 2, f32>(&left.r#type(), &right.r#type()).unwrap();
    let concrete = mixed::definition(&left.r#type(), &right.r#type()).unwrap();
    assert_eq!(generated.semantic_key().unwrap(), concrete.semantic_key().unwrap());
    generated.verify().unwrap();
    assert_eq!(matmul::<bf16, 2, bf16, _>(&left, &right), Ok(product.converted_to(DataType::BF16).unwrap()));
}

#[test]
fn test_kernel_specialized_matmul_validation() {
    let matrix = ArrayType::new_static(DataType::F32, [3, 3]);
    assert_eq!(
        matmul::definition::<bf16, 2, f32>(&matrix, &matrix).unwrap_err(),
        KernelError::Type(TypeError::invalid("kernel input `left` requires data type `BF16` and rank `2`")),
    );
    assert_eq!(
        matmul::definition::<f32, 0, f32>(&matrix, &matrix).unwrap_err(),
        KernelError::Type(TypeError::invalid("kernel output tile extents must be positive")),
    );
}

#[test]
fn test_kernel_specialized_grid() {
    let input = Array::vector(vec![2i32, 4, 6]).unwrap();
    assert_eq!(shift::<2, i32, _>(&input), Ok(Array::vector(vec![4i32, 6, 8]).unwrap()));
    let definition = shift::definition::<2, i32>(&input.r#type()).unwrap();
    assert_eq!(definition.operation().grid().static_extents(), Some(vec![2]));
    definition.verify().unwrap();
    assert_eq!(
        shift::definition::<4, i32>(&input.r#type()).unwrap_err(),
        KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied")),
    );
    assert_eq!(
        shift::definition::<0, i32>(&input.r#type()).unwrap_err(),
        KernelError::Type(TypeError::invalid("kernel shape ceiling division requires a positive divisor")),
    );
}

#[test]
fn test_kernel_specialized_prefetch() {
    let offset = Array::scalar(1i32).unwrap();
    let input = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
    let state = Array::vector(vec![0f32; 2]).unwrap();
    assert_eq!(nested::gather::<f32, i32, 2, _>(&offset, &input, &state), Ok(Array::vector(vec![3f32, 4.]).unwrap()));
    let invalid = ArrayType::scalar(DataType::F32);
    assert_eq!(
        nested::gather::definition::<f32, f32, 2>(&invalid, &input.r#type(), &state.r#type()).unwrap_err(),
        KernelError::Type(TypeError::invalid(format!(
            "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` input must be a rank-0 integer array but has type `{invalid}`",
        ))),
    );
}

#[test]
fn test_kernel_specialized_zero_inputs() {
    /// Constructs a static vector without an input from which to infer the call domain.
    #[kernel(crate = "kernels_alias")]
    fn sequence<const LENGTH: usize, T: ArrayElement>(
        #[output(data_type = T, shape = [LENGTH * 2])] output: &mut Array,
    ) {
        let values = scratch::<T>([LENGTH * 2]);
        values.store(iota::<T>(LENGTH * 2) + iota_nd::<T>([LENGTH * 2], 0));
        output.store(values.load() + full::<T>([LENGTH * 2], 2) + ones::<T>([LENGTH * 2]));
    }
    assert_eq!(sequence::<2, i16, Array>(), Ok(Array::vector(vec![3i16, 5, 7, 9]).unwrap()));
    assert_eq!(sequence::<0, i32, Array>(), Ok(Array::vector(Vec::<i32>::new()).unwrap()));
    assert_eq!(
        sequence::definition::<{ usize::MAX }, i32>().unwrap_err(),
        KernelError::Type(TypeError::invalid(format!(
            "kernel shape metadata arithmetic `{} * 2` overflows",
            usize::MAX,
        ))),
    );
}

#[test]
fn test_kernel_specialized_casts() {
    /// Combines a cast of a grid coordinate with a cast of an ordinary array.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn offset<T: ArrayElement>(
        #[input(data_type = I32, rank = 1, block = [1], index = [i])] input: &Array,
        #[output(data_type = T, shape = [2], block = [1], index = [i])] output: &mut Array,
    ) {
        output.store((input.load() as T) + (i as T));
    }
    let input = Array::vector(vec![3i32, 7]).unwrap();
    assert_eq!(offset::<i64, _>(&input), Ok(Array::vector(vec![3i64, 8]).unwrap()));
    assert_eq!(offset::<f32, _>(&input), Ok(Array::vector(vec![3f32, 8.]).unwrap()));

    /// The scalar representation of the dimension is already an `i64`, so this cast needs no further conversion.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn fixed_offset(
        #[input(data_type = I32, rank = 1, block = [1], index = [i])] input: &Array,
        #[output(data_type = I64, shape = [2], block = [1], index = [i])] output: &mut Array,
    ) {
        output.store((input.load() as i64) + (i as i64));
    }
    let specialized = offset::definition::<i64>(&input.r#type()).unwrap();
    let concrete = fixed_offset::definition(&input.r#type()).unwrap();
    assert_eq!(specialized.semantic_key().unwrap(), concrete.semantic_key().unwrap());
}

#[test]
fn test_kernel_specialized_literal_casts() {
    /// Converts the original floating-point spelling directly to the selected element type.
    #[kernel(crate = "kernels_alias")]
    fn rounded<T: ArrayElement>(#[output(data_type = T, shape = [])] output: &mut Array) {
        output.store(1.0000000596046448 as T);
    }
    assert_eq!(rounded::<f32, Array>(), Ok(Array::scalar(1.0000001f32).unwrap()));

    /// Narrowing an unsuffixed integer checks its range once the element type is known.
    #[kernel(crate = "kernels_alias")]
    fn narrowed<T: ArrayElement>(#[output(data_type = T, shape = [])] output: &mut Array) {
        output.store(256 as T);
    }
    assert_eq!(narrowed::<u16, Array>(), Ok(Array::scalar(256u16).unwrap()));
    assert_eq!(
        narrowed::definition::<u8>().unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel literal `256` is out of range for the element data type `u8`",
        ))),
    );
}
