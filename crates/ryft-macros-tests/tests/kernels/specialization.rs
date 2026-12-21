//! Specialization of kernel definitions and their portable callables by element type and static size.

use indoc::indoc;
use pretty_assertions::assert_eq;
use ryft_core::{
    ADD_OPERATION_NAME, Array, ArrayElement, ArrayType, DIMENSION_FROM_SCALAR_OPERATION_NAME, DataType,
    DimensionBounds, DimensionVariable, InstructionId, LogicalMesh, MeshAxis, MeshAxisType, Operation, ProgramError,
    ReferenceRoot, Shape, Sharding, Tolerance, TypeError, Typed, bf16,
};
use ryft_kernels::{
    KernelContract, KernelContractError, KernelDefinition, KernelEnvironment, KernelError, KernelInitializationError,
    KernelNumerics, WAIT_OPERATION_NAME,
};
use ryft_macros::kernel;

use super::helpers::{CALLS, count};

/// A use that disappears during tracing leaves both the executable and the private allocation proof unchanged.
fn check_specialized_scratch(expected: &KernelDefinition, actual: &KernelDefinition, result: f32, private: bool) {
    assert_eq!(actual.body().to_string(), expected.body().to_string());
    assert_eq!(actual.references(), expected.references());
    assert_eq!(actual.semantic_key().unwrap(), expected.semantic_key().unwrap());
    let restored = KernelDefinition::from_source(actual.to_source().unwrap()).unwrap();
    assert_eq!(restored.body().to_string(), actual.body().to_string());
    assert_eq!(restored.references(), actual.references());
    assert_eq!(restored.semantic_key().unwrap(), actual.semantic_key().unwrap());
    for definition in [actual, &restored] {
        let allocation = InstructionId::new(definition.body().entry_region_ref().id(), 0);
        assert_eq!(definition.verify().unwrap().private_scratch(allocation).is_some(), private);
        let input = Array::scalar(3.0f32).unwrap();
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::scalar(result).unwrap()]));
    }
}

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

/// Checks resolution of relative paths and unqualified constants in the caller's module.
mod nested {
    use ryft_macros::kernel;

    /// Number of programs, deliberately named after the generated preparation function.
    #[allow(non_upper_case_globals)]
    const prepare: usize = 2;

    /// Number of elements per program, also named after a generated function.
    #[allow(non_upper_case_globals)]
    const definition: usize = 3;

    /// Step size in the launch and in the body, named after the specialization function.
    #[allow(non_upper_case_globals)]
    const specialize: usize = 1;

    /// Computes an ordered difference independently of the caller's type parameters.
    #[kernel(inline, crate = "kernels_alias")]
    pub(super) fn difference(left: &Array, right: &Array) -> Array {
        left - right
    }

    /// Resolves all three constants in the launch metadata and the traced body.
    #[kernel(crate = "kernels_alias", grid(i = prepare))]
    pub(super) fn blocks(
        #[output(data_type = I32, shape = [prepare * definition * specialize], block = [definition], index = [i])]
        output: &mut Array,
    ) {
        output.store(iota::<i32>(definition) + scalar::<i32>(prepare * specialize));
    }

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

/// Source line of the addition emitted by each invocation of the inner loop.
const PREFIX_ADD_LINE: u32 = line!() + 15;

/// Reduces a static prefix in groups. The last group need not be full.
#[kernel(crate = "kernels_alias", requires = WIDTH <= input.shape()[0])]
fn prefix<const WIDTH: usize, const GROUP: usize, const ADD_BIAS: usize>(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[input(data_type = I32, rank = 0)] bias: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    #[specialize]
    let mut total = if ADD_BIAS == 1 { count(bias.load()) } else { zeros::<i32>([]) };
    #[unroll]
    for group in 0..WIDTH.div_ceil(GROUP) {
        #[unroll]
        for i in group * GROUP..((group + 1) * GROUP).min(WIDTH) {
            total += count(input.index(0, i).load());
        }
    }
    output.store(total);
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
fn test_kernel_contract() {
    /// Uses the same type for both operands, so exchanging them passes every type check.
    #[kernel(crate = "kernels_alias")]
    fn subtract<T: ArrayElement>(
        #[input(data_type = T, rank = 0)] left: &Array,
        #[input(data_type = T, rank = 0)] right: &Array,
        #[output(data_type = T, shape = [])] output: &mut Array,
    ) {
        output.store(nested::difference(left.load(), right.load()));
    }

    /// Swaps the operands without changing their positions in the public signature.
    #[kernel(crate = "kernels_alias")]
    fn reversed(
        #[input(data_type = I32, rank = 0)] left: &Array,
        #[input(data_type = I32, rank = 0)] right: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(right.load() - left.load());
    }

    /// A single-element vector cannot replace a scalar.
    #[kernel(crate = "kernels_alias")]
    fn vector(
        #[input(data_type = I32, rank = 0)] left: &Array,
        #[input(data_type = I32, rank = 0)] right: &Array,
        #[output(data_type = I32, shape = [1])] output: &mut Array,
    ) {
        output.store((left.load() - right.load()).reshape([1]));
    }

    let left = Array::scalar(5i32).unwrap();
    let right = Array::scalar(3i32).unwrap();
    let expected = [Array::scalar(5i32 - 3).unwrap()];
    let (forward, binder) = subtract::specialize::<i32>(&left.r#type(), &right.r#type()).unwrap();
    let contract = binder.contract("difference", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact).unwrap();
    let backward = reversed::definition(&left.r#type(), &right.r#type()).unwrap();
    let incompatible = vector::definition(&left.r#type(), &right.r#type()).unwrap();
    assert_ne!(forward.semantic_key().unwrap(), backward.semantic_key().unwrap());
    assert_eq!(contract.validate_kernel(&forward.verify().unwrap()), Ok(()));
    assert_eq!(contract.validate_kernel(&backward.verify().unwrap()), Ok(()));
    assert_eq!(
        contract.validate_kernel(&incompatible.verify().unwrap()),
        Err(KernelContractError::OutputType {
            index: 0,
            expected: ArrayType::scalar(DataType::I32),
            actual: ArrayType::new_static(DataType::I32, [1]),
        }),
    );

    let ((first, second), finish) = binder.bind(&left, &right).unwrap();
    let actual = forward.interpret(vec![first, second], 1).unwrap();
    assert_eq!(contract.validate_outputs(&expected, &actual), Ok(()));
    assert_eq!(finish(actual), Ok(expected[0].clone()));
    let swapped = reversed(&left, &right).unwrap();
    assert_eq!(
        contract.validate_outputs(&expected, &[swapped]),
        Err(KernelContractError::Mismatch { index: 0, element: 0 }),
    );
}

#[test]
fn test_kernel_contract_placed_state() {
    /// Updates state in place and returns the value previously stored there.
    #[kernel(crate = "kernels_alias")]
    fn update(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[inout(data_type = F32, rank = 1)] state: &mut Array,
        #[output(data_type = F32, shape = [state.shape()[0]])] previous: &mut Array,
    ) {
        previous.store(state.load());
        state.store(input.load());
    }

    let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
    let sharding = Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap();
    let placed = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding).unwrap();
    let (definition, binder) = update::specialize(&placed, &placed).unwrap();
    let tolerance = KernelNumerics::Approximate(Tolerance::new(0.0, 0.0, 1).unwrap());
    let policy = KernelNumerics::PerOutput([KernelNumerics::Exact, tolerance.clone()].into());
    let contract = binder.contract("update", 1, KernelEnvironment::Interpreter, policy).unwrap();
    assert_eq!(contract.input_types(), &[placed.clone(), placed.clone()]);
    assert_eq!(contract.output_types(), &[placed.clone(), placed]);
    assert_eq!(contract.aliases(), &[(0, 1)]);
    assert_eq!(contract.validate_kernel(&definition.verify().unwrap()), Ok(()));
    let derived = KernelContract::from_kernel(
        &definition.verify().unwrap(),
        2,
        KernelEnvironment::Interpreter,
        contract.numerics().clone(),
        contract.input_types().to_vec(),
    )
    .unwrap();
    assert_eq!(derived.aliases(), contract.aliases());
    assert_eq!(derived.version(), 2);
    assert_eq!(
        binder.contract(
            definition.semantic_key().unwrap(),
            2,
            KernelEnvironment::Interpreter,
            contract.numerics().clone()
        ),
        Ok(derived),
    );
    assert_eq!(
        binder.contract("update", 1, KernelEnvironment::Interpreter, tolerance),
        Err(KernelContractError::RequiresExact { index: 0 }),
    );
}

#[test]
fn test_kernel_contract_prefetch() {
    let offset = ArrayType::scalar(DataType::I32);
    let input = ArrayType::new_static(DataType::F32, [4]);
    let state = ArrayType::new_static(DataType::F32, [2]);
    let (definition, binder) = nested::gather::specialize::<f32, i32, 2>(&offset, &input, &state).unwrap();
    let contract = binder.contract("gather", 2, KernelEnvironment::Interpreter, KernelNumerics::Exact).unwrap();
    assert_eq!(contract.aliases(), &[(0, 1)]);
    assert_eq!(contract.input_types(), &[input, state.clone(), offset]);
    assert_eq!(contract.output_types(), &[state]);
    assert_eq!(
        definition.verify().unwrap_err(),
        KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
    );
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
fn test_kernel_specialized_constants() {
    assert_eq!(nested::blocks::<Array>(), Ok(Array::vector(vec![2i32, 3, 4, 2, 3, 4]).unwrap()));
}

#[test]
fn test_kernel_specialized_prefetch() {
    let offset = Array::scalar(1i32).unwrap();
    let input = Array::vector(vec![1f32, 2., 3., 4.]).unwrap();
    let state = Array::vector(vec![0f32; 2]).unwrap();
    assert_eq!(nested::gather::<f32, i32, 2, _>(&offset, &input, &state), Ok(Array::vector(vec![3f32, 4.]).unwrap()));
    let (definition, binder) =
        nested::gather::specialize::<f32, i32, 2>(&offset.r#type(), &input.r#type(), &state.r#type()).unwrap();
    let ((values, initial, index), finish) = binder.bind(&offset, &input, &state).unwrap();
    let outputs = definition.interpret(vec![values, initial, index], 1).unwrap();
    assert_eq!(finish(outputs), Ok(Array::vector(vec![3f32, 4.]).unwrap()));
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
    let (definition, binder) = sequence::specialize::<2, i16>().unwrap();
    let ((), finish) = binder.bind::<Array>().unwrap();
    assert_eq!(finish(definition.interpret(vec![], 1).unwrap()), Ok(Array::vector(vec![3i16, 5, 7, 9]).unwrap()));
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

#[test]
fn test_kernel_unrolled_program() {
    /// The empty prefix needs no input loads.
    #[kernel(crate = "kernels_alias")]
    fn empty(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[input(data_type = I32, rank = 0)] bias: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(zeros::<i32>([]));
    }

    /// An unbiased one-element prefix adds the first element to zero.
    #[kernel(crate = "kernels_alias")]
    fn one(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[input(data_type = I32, rank = 0)] bias: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(zeros::<i32>([]) + input.index(0, 0).load());
    }

    /// Three entries require one full group and one partial group when unrolled by two.
    #[kernel(crate = "kernels_alias")]
    fn three(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[input(data_type = I32, rank = 0)] bias: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(bias.load() + input.index(0, 0).load() + input.index(0, 1).load() + input.index(0, 2).load());
    }

    let input = Array::vector(vec![2i32, 5, 7]).unwrap();
    let bias = Array::scalar(11i32).unwrap();
    let arguments = (&input.r#type(), &bias.r#type());
    for (unrolled, explicit, calls) in [
        (prefix::definition::<0, 1, 0> as fn(_, _) -> _, empty::definition as fn(_, _) -> _, 0),
        (prefix::definition::<1, 1, 0>, one::definition, 1),
        (prefix::definition::<3, 2, 1>, three::definition, 4),
    ] {
        CALLS.set(0);
        let definition = unrolled(arguments.0, arguments.1).unwrap();
        assert_eq!(CALLS.get(), calls);
        definition.verify().unwrap();
        let reference = explicit(arguments.0, arguments.1).unwrap();
        assert_eq!(definition.semantic_key().unwrap(), reference.semantic_key().unwrap());
        assert_eq!(definition.body().to_string(), reference.body().to_string());
    }
    assert_eq!(prefix::<0, 1, 0, _>(&input, &bias), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(prefix::<1, 1, 0, _>(&input, &bias), Ok(Array::scalar(2i32).unwrap()));
    assert_eq!(prefix::<3, 2, 1, _>(&input, &bias), Ok(Array::scalar(25i32).unwrap()));

    let full = prefix::definition::<3, 1, 1>(arguments.0, arguments.1).unwrap();
    let unbiased = prefix::definition::<3, 1, 0>(arguments.0, arguments.1).unwrap();
    assert_ne!(full.semantic_key().unwrap(), unbiased.semantic_key().unwrap());
    let locations = full
        .body()
        .instructions()
        .iter()
        .filter(|instruction| instruction.operation().name() == ADD_OPERATION_NAME)
        .map(|instruction| instruction.provenance().as_scope().unwrap().0.name())
        .collect::<Vec<_>>();
    assert_eq!(locations, vec![format!("{}:{PREFIX_ADD_LINE}:13", file!()); 3]);
}

#[test]
fn test_kernel_specialized_loop_captures() {
    /// The only use of the allocation in a loop occurs in an optional update.
    #[kernel(crate = "kernels_alias")]
    fn specialized<const ENABLED: usize>(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let slot = scratch::<f32>([]);
        slot.store(input.load());
        let mut total = zeros::<f32>([]);
        for i in 0..2 {
            #[specialize]
            if ENABLED == 1 {
                total += count(slot.load());
            }
            total += 1.0f32;
        }
        output.store(slot.load() + total);
    }

    /// A non-empty unrolled range has the same dependencies as the corresponding specialized branch.
    #[kernel(crate = "kernels_alias")]
    fn unrolled<const COUNT: usize>(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let slot = scratch::<f32>([]);
        slot.store(input.load());
        let mut total = zeros::<f32>([]);
        for i in 0..2 {
            #[unroll]
            for j in 0..COUNT {
                total += count(slot.load());
            }
            total += 1.0f32;
        }
        output.store(slot.load() + total);
    }

    /// The loop carries only its index and total.
    #[kernel(crate = "kernels_alias")]
    fn baseline(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let slot = scratch::<f32>([]);
        slot.store(input.load());
        let mut total = zeros::<f32>([]);
        for i in 0..2 {
            total += 1.0f32;
        }
        output.store(slot.load() + total);
    }

    let scalar = ArrayType::scalar(DataType::F32);
    let expected = baseline::definition(&scalar).unwrap();
    CALLS.set(0);
    check_specialized_scratch(&expected, &specialized::definition::<0>(&scalar).unwrap(), 5.0, true);
    check_specialized_scratch(&expected, &unrolled::definition::<0>(&scalar).unwrap(), 5.0, true);
    assert_eq!(CALLS.get(), 0);
    let enabled = specialized::definition::<1>(&scalar).unwrap();
    let non_empty = unrolled::definition::<1>(&scalar).unwrap();
    assert_ne!(expected.semantic_key().unwrap(), enabled.semantic_key().unwrap());
    check_specialized_scratch(&enabled, &non_empty, 11.0, false);
    assert_eq!(CALLS.get(), 2);
}

#[test]
fn test_kernel_specialized_condition_captures() {
    /// The update to `other` survives only in the enabled specialization. In the other case both arms of
    /// the staged condition return the original `other` and neither arm needs the allocation.
    #[kernel(crate = "kernels_alias")]
    fn specialized<const ENABLED: usize>(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let slot = scratch::<f32>([]);
        slot.store(input.load());
        let mut total = zeros::<f32>([]);
        let mut other = ones::<f32>([]);
        if input.load() > 0.0 {
            #[specialize]
            if ENABLED == 1 {
                other += count(slot.load());
            }
            total += 1.0f32;
        } else {
            total -= 1.0f32;
        }
        let adjustment = if total > 0.0 {
            #[specialize]
            let value = if ENABLED == 1 { count(slot.load()) } else { 2.0f32 };
            value
        } else {
            -1.0f32
        };
        output.store(slot.load() + total + other + adjustment);
    }

    /// The last condition only needs its predicate to create its nested contexts.
    #[kernel(crate = "kernels_alias")]
    fn baseline(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let slot = scratch::<f32>([]);
        slot.store(input.load());
        let mut total = zeros::<f32>([]);
        let other = ones::<f32>([]);
        if input.load() > 0.0 {
            total += 1.0f32;
        } else {
            total -= 1.0f32;
        }
        let adjustment = if total > 0.0 { 2.0f32 } else { -1.0f32 };
        output.store(slot.load() + total + other + adjustment);
    }

    let scalar = ArrayType::scalar(DataType::F32);
    let expected = baseline::definition(&scalar).unwrap();
    CALLS.set(0);
    check_specialized_scratch(&expected, &specialized::definition::<0>(&scalar).unwrap(), 7.0, true);
    assert_eq!(CALLS.get(), 0);
    let enabled = specialized::definition::<1>(&scalar).unwrap();
    assert_eq!(CALLS.get(), 2);
    let allocation = InstructionId::new(enabled.body().entry_region_ref().id(), 0);
    assert_eq!(enabled.verify().unwrap().private_scratch(allocation), None);
    assert_eq!(enabled.interpret(vec![Array::scalar(3.0f32).unwrap()], 1), Ok(vec![Array::scalar(11.0f32).unwrap()]));
    assert_eq!(enabled.interpret(vec![Array::scalar(-3.0f32).unwrap()], 1), Ok(vec![Array::scalar(-4.0f32).unwrap()]));
}

#[test]
fn test_kernel_unrolled_regions() {
    /// Static assignments nested inside a staged loop must propagate to its enclosing region.
    #[kernel(crate = "kernels_alias")]
    fn nested<const COUNT: usize>(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let mut total = zeros::<i32>([]);
        #[specialize]
        if COUNT == 0 {
            total = count(total);
        } else if COUNT > 1 {
            for step in 0..2 {
                #[unroll]
                for i in 0..COUNT {
                    #[specialize]
                    if i == 0 {
                        total += scalar::<i32>(i + 1);
                    } else {
                        if step == 1 {
                            total += scalar::<i32>(i);
                        }
                    }
                }
            }
        }
        output.store(total);
    }
    CALLS.set(0);
    assert_eq!(nested::<3, Array>(), Ok(Array::scalar(5i32).unwrap()));
    assert_eq!(nested::<1, Array>(), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(CALLS.get(), 0);
    assert_eq!(nested::<0, Array>(), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn test_kernel_unrolled_copies() {
    /// Each iteration creates a fresh destination and waits for its own copy.
    #[kernel(crate = "kernels_alias")]
    fn copied(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = zeros::<i32>([]);
        #[unroll]
        for i in 0..input.shape()[0] {
            let staging = scratch::<i32>([input.shape()[0]]);
            let token = input.copy_to(staging);
            token.wait();
            total += staging.index(0, i).load();
        }
        output.store(total);
    }
    let input = Array::vector(vec![2i32, 3]).unwrap();
    let definition = copied::definition(&input.r#type()).unwrap();
    definition.verify().unwrap();
    assert_eq!(
        definition.body().to_string(),
        indoc! {"
            lambda %0:ref<i32[2]>, %1:ref<i32[]> .
            let %2:i32[] = zero [type=i32[]]
                %3:ref<i32[2]> = scratch [alignment=4]
                %4:ref<token[]> = async_copy %0 %3
                () = wait %4
                %5:i32[] = reference_read [transforms=[index(axis=0, index=0)]] %3
                %6:i32[] = add %2 %5
                %7:ref<i32[2]> = scratch [alignment=4]
                %8:ref<token[]> = async_copy %0 %7
                () = wait %8
                %9:i32[] = reference_read [transforms=[index(axis=0, index=1)]] %7
                %10:i32[] = add %6 %9
                () = reference_write %1 %10
            in ()"
        },
    );
    assert_eq!(copied(&input), Ok(Array::scalar(5i32).unwrap()));
}

#[test]
fn test_kernel_unrolled_wait() {
    /// A copy made before an unrolled loop is consumed exactly once only when that loop has one iteration.
    #[kernel(crate = "kernels_alias")]
    fn consume<const N: usize>(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let token = input.copy_to(output);
        #[unroll]
        for i in 0..N {
            token.wait();
        }
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let pending = consume::definition::<0>(&scalar).unwrap();
    let instruction = InstructionId::new(pending.body().entry_region_ref().id(), 0);
    assert_eq!(
        pending.verify().map(|_| ()),
        Err(KernelInitializationError::UnwaitedCopy {
            token: ReferenceRoot::Allocation { instruction, output_index: 0 }
        }),
    );
    consume::definition::<1>(&scalar).unwrap().verify().unwrap();
    assert_eq!(
        consume::definition::<2>(&scalar).unwrap_err(),
        KernelError::Program(ProgramError::MalformedProgram(format!(
            "`{WAIT_OPERATION_NAME}` consumes a reference whose alias family `{WAIT_OPERATION_NAME}` already consumed",
        ))),
    );
}

#[test]
fn test_kernel_unrolled_budget() {
    /// One outer loop iteration and all its inner loop iterations are charged separately.
    #[kernel(crate = "kernels_alias")]
    fn nested<const N: usize>(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let mut unchanged = zeros::<i32>([]);
        #[unroll]
        for i in 0..2 {
            #[unroll]
            for j in 0..N {
                unchanged = count(unchanged);
            }
        }
        output.store(unchanged);
    }
    CALLS.set(0);
    nested::definition::<510>().unwrap().verify().unwrap();
    assert_eq!(CALLS.replace(0), 1020);
    nested::definition::<511>().unwrap().verify().unwrap();
    assert_eq!(CALLS.replace(0), 1022);
    assert_eq!(
        nested::definition::<512>().unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel definition exceeds the limit of `1024` unrolled iterations",
        ))),
    );
    assert_eq!(CALLS.replace(0), 1022);
}

#[test]
fn test_kernel_static_metadata_errors() {
    /// Short-circuiting in the condition and checked arithmetic in a range share the metadata evaluation rules.
    #[kernel(crate = "kernels_alias")]
    fn validated<const DIVISOR: usize, const END: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = zeros::<i32>([]);
        #[specialize]
        if input.shape()[0] > 0 && input.shape()[0] / DIVISOR == 2 {
            #[unroll]
            for i in 0..END + 1 {
                total += scalar::<i32>(i);
            }
        }
        output.store(total);
    }
    let empty = ArrayType::new_static(DataType::I32, [0]);
    validated::definition::<0, { usize::MAX }>(&empty).unwrap().verify().unwrap();
    let pair = ArrayType::new_static(DataType::I32, [2]);
    let division = TypeError::invalid("kernel shape metadata arithmetic `2 / 0` divides by zero");
    assert_eq!(
        validated::definition::<0, 1>(&pair).unwrap_err(),
        KernelError::Program(ProgramError::custom(KernelError::Type(division))),
    );
    let overflow = TypeError::invalid(format!("kernel shape metadata arithmetic `{} + 1` overflows", usize::MAX));
    assert_eq!(
        validated::definition::<1, { usize::MAX }>(&pair).unwrap_err(),
        KernelError::Program(ProgramError::custom(KernelError::Type(overflow))),
    );
    let size = DimensionVariable::new("size", DimensionBounds::unbounded());
    let dynamic = ArrayType::new(DataType::I32, Shape::new(vec![size.into()]));
    assert_eq!(
        validated::definition::<1, 1>(&dynamic).unwrap_err(),
        KernelError::Type(TypeError::invalid("whole array kernel parameters require a static shape")),
    );
}
