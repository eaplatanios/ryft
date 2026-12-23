//! Bounded kernel loops with predicates evaluated at runtime.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{
    Array, ArrayIrOperation, ArrayType, DataType, MAX_DIMENSION_EXTENT, ProgramError, TypeError, WHILE_OPERATION_NAME,
};
use kernels_alias::{KernelDefinition, KernelError, KernelInitializationError, KernelOperation};

use super::helpers::{CALLS, count};

/// Adds the first `length` positive integers, up to the static limit. Only the predicate reads the input.
#[kernel(crate = "kernels_alias")]
fn triangle<const LIMIT: usize>(
    #[input(data_type = I32, rank = 0)] length: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let mut step = 0i32;
    let mut total = 0i32;
    #[bound(LIMIT)]
    while count(step < length.load()) {
        step += 1i32;
        total = count(total + step);
    }
    output.store(total);
}

/// Checks the same condition at each step of a fixed range.
#[kernel(crate = "kernels_alias")]
fn guarded<const LIMIT: usize>(
    #[input(data_type = I32, rank = 0)] length: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let mut total = 0i32;
    for step in 0..LIMIT {
        if (step as i32) < length.load() {
            total += (step as i32) + 1i32;
        }
    }
    output.store(total);
}

/// The bound on the outer loop uses a relative path that moves into the generated definition module.
const OUTER_LIMIT: usize = 2;

/// The nested predicate reads both the inline input and local state.
#[kernel(inline, crate = "kernels_alias")]
fn repeat(limit: &Array) -> Array {
    let mut total = 0i32;
    #[bound(4)]
    while total < limit {
        total += 1i32;
    }
    total
}

#[test]
fn test_kernel_while_loop() {
    let scalar = ArrayType::scalar(DataType::I32);
    CALLS.set(0);
    let definition = triangle::definition::<4>(&scalar).unwrap();
    assert_eq!(CALLS.get(), 2);
    definition.verify().unwrap();
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    assert_eq!(restored.body().to_string(), definition.body().to_string());
    assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
    assert_eq!(restored.references(), definition.references());

    for (length, sum) in [(0i32, 0i32), (1, 1), (3, 6), (4, 10), (8, 10)] {
        let length = Array::scalar(length).unwrap();
        let result = Array::scalar(sum).unwrap();
        assert_eq!(restored.interpret(vec![length.clone()], 1), Ok(vec![result.clone()]));
        assert_eq!(guarded::<4, _>(&length), Ok(result));
    }
    assert_eq!(CALLS.get(), 2);
    assert_eq!(triangle::<1, _>(&Array::scalar(8i32).unwrap()), Ok(Array::scalar(1i32).unwrap()));
    assert_ne!(definition.semantic_key().unwrap(), triangle::definition::<3>(&scalar).unwrap().semantic_key().unwrap());
}

#[test]
fn test_kernel_while_loop_pipeline_stages() {
    /// Both attribute orders attach the hint to the loop whose bound controls the number of updates.
    #[kernel(crate = "kernels_alias")]
    fn accumulate<const STAGES: usize>(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let mut total = 0i32;

        #[bound(4)]
        #[pipeline(stages = STAGES)]
        while true {
            total += 1i32;
        }

        #[pipeline(r#stages = 1)]
        #[bound(2)]
        while true {
            total += 10i32;
        }

        output.store(total);
    }

    let definition = accumulate::definition::<3>().unwrap();
    let loops = definition.body().instructions().iter().filter_map(|instruction| {
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            return None;
        };
        Some((operation.iteration_bound().unwrap(), operation.pipeline_stages().unwrap().get()))
    });
    assert_eq!(loops.collect::<Vec<_>>(), vec![(4, 3), (2, 1)]);
    assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(24i32).unwrap()]));
    assert_eq!(
        accumulate::definition::<0>().unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel `while` pipeline stage count must be at least 1",
        ))),
    );
}

#[test]
fn test_kernel_while_loop_batched() {
    let definition = triangle::definition::<4>(&ArrayType::scalar(DataType::I32)).unwrap();
    let batched = definition.batched(5, &[Some(0), Some(0)], 5).unwrap();
    let lengths = Array::vector(vec![0i32, 1, 3, 4, 8]).unwrap();
    let sums = Array::vector(vec![0i32, 1, 6, 10, 10]).unwrap();
    assert_eq!(batched.interpret(vec![lengths], 5), Ok(vec![sums]));
}

#[test]
fn test_kernel_while_loop_predicate_effects() {
    /// Every predicate evaluation decrements the remaining count, including the first false evaluation.
    #[kernel(crate = "kernels_alias")]
    fn decrement(
        #[inout(data_type = I32, rank = 0)] remaining: &mut Array,
        #[output(data_type = I32, shape = [])] executed: &mut Array,
    ) {
        let mut steps = 0i32;
        #[bound(3)]
        while remaining.swap(remaining.load() - 1i32) > 0i32 {
            steps += 1i32;
        }
        executed.store(steps);
    }

    for (initial, remaining, steps) in [(0i32, -1i32, 0i32), (2, -1, 2), (3, 0, 3), (7, 4, 3)] {
        assert_eq!(
            decrement(&Array::scalar(initial).unwrap()),
            Ok((Array::scalar(remaining).unwrap(), Array::scalar(steps).unwrap())),
        );
    }
}

#[test]
fn test_kernel_while_loop_nested() {
    /// A constant predicate uses the cap alone to terminate the outer loop.
    #[kernel(crate = "kernels_alias")]
    fn nested(
        #[input(data_type = I32, rank = 0)] limit: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = 0i32;
        #[bound(self::OUTER_LIMIT)]
        while true {
            total += repeat(limit.load());
        }
        output.store(total);
    }
    assert_eq!(nested(&Array::scalar(0i32).unwrap()), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(nested(&Array::scalar(3i32).unwrap()), Ok(Array::scalar(6i32).unwrap()));
    assert_eq!(nested(&Array::scalar(6i32).unwrap()), Ok(Array::scalar(8i32).unwrap()));
}

#[test]
fn test_kernel_while_loop_no_captures() {
    /// Even an empty loop state supplies a staging context for each closure.
    #[kernel(crate = "kernels_alias")]
    fn constant(#[output(data_type = I32, shape = [])] output: &mut Array) {
        #[bound(2)]
        while count(false) {
            count(9i32);
        }
        output.store(5i32);
    }
    CALLS.set(0);
    assert_eq!(constant::<Array>(), Ok(Array::scalar(5i32).unwrap()));
    assert_eq!(CALLS.get(), 2);
}

#[test]
fn test_kernel_while_loop_bounds() {
    /// Empty inputs select a path with no loop. Each unrolled iteration can contribute to another bound.
    #[kernel(crate = "kernels_alias")]
    fn size<const DIVISOR: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = 0i32;
        #[specialize]
        if input.shape()[0] > 0 {
            #[unroll]
            for i in 0..2 {
                #[bound(input.shape()[0] / DIVISOR + i)]
                while true {
                    total += 1i32;
                }
            }
        }
        output.store(total);
    }
    assert_eq!(size::<0, _>(&Array::vector(Vec::<i32>::new()).unwrap()), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(size::<2, _>(&Array::vector(vec![0i32; 4]).unwrap()), Ok(Array::scalar(5i32).unwrap()));
    assert_eq!(
        size::definition::<0>(&ArrayType::new_static(DataType::I32, [4])).unwrap_err(),
        KernelError::Program(ProgramError::custom(KernelError::Type(TypeError::invalid(
            "kernel shape metadata arithmetic `4 / 0` divides by zero",
        )))),
    );
    let scalar = ArrayType::scalar(DataType::I32);
    CALLS.set(0);
    assert_eq!(
        triangle::definition::<0>(&scalar).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
            "`{WHILE_OPERATION_NAME}` iteration bound must be at least 1",
        )))),
    );
    if usize::MAX > MAX_DIMENSION_EXTENT {
        assert_eq!(
            triangle::definition::<{ usize::MAX }>(&scalar).unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{WHILE_OPERATION_NAME}` iteration bound {} exceeds the maximum supported extent \
                 {MAX_DIMENSION_EXTENT}",
                usize::MAX,
            )))),
        );
    }
    assert_eq!(CALLS.get(), 0);
}

#[test]
fn test_kernel_while_loop_invalid_predicates() {
    /// A scalar condition must also be Boolean.
    #[kernel(crate = "kernels_alias")]
    fn integer(#[output(data_type = I32, shape = [])] output: &mut Array) {
        #[bound(1)]
        while 1i32 {}
        output.store(0i32);
    }

    /// An array of predicates would require per-element masking of the body.
    #[kernel(crate = "kernels_alias")]
    fn vector(
        #[input(data_type = Boolean, rank = 1)] flags: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        #[bound(1)]
        while flags.load() {}
        output.store(0i32);
    }
    assert_eq!(
        integer::definition().unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel `while` predicate must be a rank-0 Boolean array, but got `i32[]`",
        ))),
    );
    assert_eq!(
        vector::definition(&ArrayType::new_static(DataType::Boolean, [1])).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel `while` predicate must be a rank-0 Boolean array, but got `bool[1]`",
        ))),
    );
}

#[test]
fn test_kernel_while_loop_initialization() {
    /// A write in the body is insufficient even when the author knows the predicate starts true.
    #[kernel(crate = "kernels_alias")]
    fn incomplete(#[output(data_type = I32, shape = [])] output: &mut Array) {
        #[bound(1)]
        while true {
            output.store(1i32);
        }
    }
    assert_eq!(
        incomplete::definition().unwrap().verify().map(|_| ()),
        Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
    );
}

#[test]
fn test_kernel_while_loop_copy_completion() {
    /// Each iteration starts and finishes its own copy before reading the destination.
    #[kernel(crate = "kernels_alias")]
    fn copy(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut total = 0i32;
        #[bound(2)]
        while true {
            let staging = scratch::<i32>([]);
            let token = input.copy_to(staging);
            token.wait();
            total += staging.load();
        }
        output.store(total);
    }

    /// Even a single iteration cannot leave a copy pending when the body returns.
    #[kernel(crate = "kernels_alias")]
    fn missing(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        #[bound(1)]
        while true {
            let staging = scratch::<i32>([]);
            let _token = input.copy_to(staging);
        }
        output.store(0i32);
    }

    let scalar = ArrayType::scalar(DataType::I32);
    copy::definition(&scalar).unwrap().verify().unwrap();
    assert_eq!(copy(&Array::scalar(7i32).unwrap()), Ok(Array::scalar(14i32).unwrap()));
    assert!(matches!(
        missing::definition(&scalar).unwrap().verify(),
        Err(KernelInitializationError::UnwaitedCopy { .. }),
    ));
}
