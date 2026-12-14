//! Region inputs and assignments of staged loops and conditions.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{Array, ArrayType, DataType, ProgramError};
use kernels_alias::{KernelDefinition, KernelError, KernelInitializationError, KernelRead, WAIT_OPERATION_NAME};

/// Reads the selected scalar through a borrowed view.
fn read<V>(source: &impl KernelRead<V>) -> Result<V, ProgramError> {
    source.load()
}

/// Exercises one independent region at each point in a copy's lifetime. A named token and an immediate wait must
/// produce identical programs when the wait precedes the region.
macro_rules! check_copy {
    // Use the supplied name in the local declaration and the region so both have the same macro hygiene.
    ($value:ident, $region:expr, $expected:expr) => {{
        #[kernel(crate = "kernels_alias")]
        fn pending(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let token = input.copy_to(staging);
            let mut $value = other.load();
            $region;
            token.wait();
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn waited(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let token = input.copy_to(staging);
            token.wait();
            let mut $value = other.load();
            $region;
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn chained(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            input.copy_to(staging).wait();
            let mut $value = other.load();
            $region;
            output.store(staging.load() + $value);
        }

        #[kernel(crate = "kernels_alias")]
        fn later(
            #[input(data_type = I32, rank = 0)] input: &Array,
            #[input(data_type = I32, rank = 0)] other: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch::<i32>([]);
            let mut $value = other.load();
            $region;
            let token = input.copy_to(staging);
            token.wait();
            output.store(staging.load() + $value);
        }

        let scalar = ArrayType::scalar(DataType::I32);
        let named = waited::definition(&scalar, &scalar).unwrap();
        let immediate = chained::definition(&scalar, &scalar).unwrap();
        assert_eq!(named.body().to_string(), immediate.body().to_string());
        assert_eq!(named.semantic_key().unwrap(), immediate.semantic_key().unwrap());

        for definition in [
            pending::definition(&scalar, &scalar).unwrap(),
            named,
            immediate,
            later::definition(&scalar, &scalar).unwrap(),
        ] {
            definition.verify().unwrap();
            let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
            assert_eq!(restored.body().to_string(), definition.body().to_string());
            assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        }

        let input = Array::scalar(17i32).unwrap();
        let other = Array::scalar(4i32).unwrap();
        let expected = Array::scalar($expected).unwrap();
        assert_eq!(pending(&input, &other), Ok(expected.clone()));
        assert_eq!(waited(&input, &other), Ok(expected.clone()));
        assert_eq!(chained(&input, &other), Ok(expected.clone()));
        assert_eq!(later(&input, &other), Ok(expected));
    }};
}

#[test]
fn test_kernel_copy_across_statement_condition() {
    check_copy!(
        value,
        if value > 0 {
            value += 1;
        },
        22i32
    );
}

#[test]
fn test_kernel_copy_across_value_condition() {
    check_copy!(value, value = if value > 0 { value + 1 } else { value }, 22i32);
}

#[test]
fn test_kernel_copy_across_loop() {
    check_copy!(
        value,
        for index in 0..2 {
            value += 1;
        },
        23i32
    );
}

#[test]
fn test_kernel_copy_across_inactive_view_access() {
    /// A read through a borrowed view is observable even when the caller discards its result. An empty unrolled
    /// range never performs that read, so neither the condition nor the loop needs the reserved destination.
    #[kernel(crate = "kernels_alias")]
    fn optional<const COUNT: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let staging = scratch::<i32>([2]);
        let selected = staging.index(0, 1);
        let token = input.copy_to(staging);
        let mut total = 0i32;
        for i in 0..2 {
            if i > 0 {
                #[unroll]
                for j in 0..COUNT {
                    read(&selected);
                }
                total += 1;
            }
        }
        token.wait();
        output.store(total + selected.load());
    }

    /// The same copy and computation without the optional access.
    #[kernel(crate = "kernels_alias")]
    fn baseline(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let staging = scratch::<i32>([2]);
        let selected = staging.index(0, 1);
        let token = input.copy_to(staging);
        let mut total = 0i32;
        for i in 0..2 {
            if i > 0 {
                total += 1;
            }
        }
        token.wait();
        output.store(total + selected.load());
    }

    let vector = ArrayType::new_static(DataType::I32, [2]);
    let expected = baseline::definition(&vector).unwrap();
    let empty = optional::definition::<0>(&vector).unwrap();
    empty.verify().unwrap();
    assert_eq!(empty.body().to_string(), expected.body().to_string());
    assert_eq!(empty.semantic_key().unwrap(), expected.semantic_key().unwrap());
    assert_eq!(empty.references(), expected.references());
    let input = Array::vector(vec![42i32, 7]).unwrap();
    assert_eq!(empty.interpret(vec![input], 1), Ok(vec![Array::scalar(8i32).unwrap()]));
    let accessed = optional::definition::<1>(&vector).unwrap();
    assert!(matches!(accessed.verify(), Err(KernelInitializationError::CrossRegionCopy { .. })));
}

#[test]
fn test_kernel_empty_captures() {
    /// All constants in the nested branches must use the innermost tracing context.
    #[kernel(crate = "kernels_alias")]
    fn select_constant(
        #[input(data_type = Boolean, rank = 0)] flag: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        for index in 0..0 {}
        if flag.load() {}
        let result = if flag.load() { if true { 11i32 } else { 12i32 } } else { 13i32 };
        output.store(result);
    }

    assert_eq!(select_constant(&Array::scalar(true).unwrap()), Ok(Array::scalar(11i32).unwrap()));
    assert_eq!(select_constant(&Array::scalar(false).unwrap()), Ok(Array::scalar(13i32).unwrap()));
}

#[test]
fn test_kernel_nested_view_capture() {
    /// The sole use of the view is a helper call two regions below the original selection. Each dynamic index
    /// must keep its declaration-time value even when the local supplying it is reassigned.
    #[kernel(crate = "kernels_alias")]
    fn gather(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[input(data_type = I32, rank = 0)] position: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut index = position.load();
        let row = input.dynamic_index(0, index);
        let element = row.dynamic_index(0, index);
        index += 1;
        let mut total = 0i32;
        for step in 0..2 {
            if index > 1 {
                total += read(&element);
            }
        }
        output.store(total + index);
    }

    let matrix = Array::matrix(3, 3, (0..9i32).collect()).unwrap();
    assert_eq!(gather(&matrix, &Array::scalar(1i32).unwrap()), Ok(Array::scalar(10i32).unwrap()));
    assert_eq!(gather(&matrix, &Array::scalar(0i32).unwrap()), Ok(Array::scalar(1i32).unwrap()));
}

#[test]
fn test_kernel_copy_invalid_accesses() {
    /// A second wait still consumes a dead handle.
    #[kernel(crate = "kernels_alias")]
    fn consumed(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let token = input.copy_to(y);
        token.wait();
        token.wait();
    }

    /// A read before the matching wait is invalid.
    #[kernel(crate = "kernels_alias")]
    fn read_pending(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let token = input.copy_to(data);
        y.store(data.load());
        token.wait();
    }

    /// Starting a copy still requires completion in its own region.
    #[kernel(crate = "kernels_alias")]
    fn missing(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let _token = input.copy_to(data);
        y.store(1i32);
    }

    /// A branch that really uses a reserved destination still receives it as a region input.
    #[kernel(crate = "kernels_alias")]
    fn reserved(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let data = scratch::<i32>([]);
        let token = input.copy_to(data);
        if true {
            data.store(42i32);
        }
        token.wait();
        y.store(data.load());
    }

    let scalar = ArrayType::scalar(DataType::I32);
    assert_eq!(
        consumed::definition(&scalar).unwrap_err(),
        KernelError::Program(ProgramError::MalformedProgram(format!(
            "`{WAIT_OPERATION_NAME}` consumes a reference whose alias family `{WAIT_OPERATION_NAME}` already \
             consumed",
        ))),
    );
    assert!(matches!(
        read_pending::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::PendingCopyAccess { .. })
    ));
    assert!(matches!(
        missing::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::UnwaitedCopy { .. })
    ));
    assert!(matches!(
        reserved::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::CrossRegionCopy { .. })
    ));
}
