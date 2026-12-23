//! Integration tests for ordinary Rust functions that stage array and dimension operations inside a kernel.

use std::cell::Cell;

use pretty_assertions::assert_eq;
use ryft_core::{
    Add, Array, ArrayIrValue, ArrayType, Context, DataType, DimensionValue, Div, EXP_OPERATION_NAME, EffectClass,
    EffectClasses, Exp, InstructionId, Mul, Operation, Print, ProgramError, ProjectedValue, Reduce, ReductionKind,
    ReferenceRoot, Reshape, Sub, TracerState, TracingContext, TypeError, Typed, ValueProjection,
};
use ryft_kernels::{
    KERNEL_CALL_OPERATION_NAME, KernelError, KernelInitializationError, KernelOperation, KernelTracer, KernelWrite,
};
use ryft_macros::kernel;

use crate::attention_softmax_block;

/// Matches the attention block's two reductions and explicit shape restorations.
pub(super) fn softmax<V: Reduce + Reshape + Sub + Exp + Div>(scores: &V) -> Result<V, ProgramError> {
    let maximum = scores.reduce(&[1], ReductionKind::Max)?.reshape([2, 1])?;
    let weights = scores.sub(&maximum)?.exp()?;
    let normalizer = weights.reduce(&[1], ReductionKind::Sum)?.reshape([2, 1])?;
    weights.div(&normalizer)
}

/// Returns the borrowed value as an owned result.
fn identity<V: Clone>(x: &V) -> Result<V, ProgramError> {
    Ok(x.clone())
}

/// Computes the position of a window from the index of its group.
fn window_index<V: Add + Mul>(group: &V, size: &V, window: &V) -> Result<V, ProgramError> {
    group.mul(size)?.add(window)
}

/// Subtracts the second value from the first so that argument order is observable.
fn difference<V: Sub>(x: &V, y: &V) -> Result<V, ProgramError> {
    x.sub(y)
}

/// Stages ordered I/O even when the result is discarded.
fn echo<V: Clone + Print>(x: &V) -> Result<V, ProgramError> {
    x.clone().print("echo")
}

thread_local! {
    pub(super) static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// Counts trace-time invocations independently on each test thread.
pub(super) fn count<V: Clone>(x: &V) -> Result<V, ProgramError> {
    CALLS.set(CALLS.get() + 1);
    Ok(x.clone())
}

/// Records a trace-time effect without borrowing storage or producing a value.
fn record<V>(_x: &V) -> Result<(), ProgramError> {
    CALLS.set(CALLS.get() + 1);
    Ok(())
}

/// Counts the call and stores the value.
fn write<V>(destination: &mut impl KernelWrite<V>, value: &V) -> Result<(), ProgramError> {
    CALLS.set(CALLS.get() + 1);
    destination.store(value)
}

/// Stores a difference and returns the old contents of the destination, which the caller may discard.
fn replace<V: Sub>(destination: &mut impl KernelWrite<V>, first: &V, second: &V) -> Result<V, ProgramError> {
    CALLS.set(CALLS.get() + 1);
    destination.swap(&first.sub(second)?)
}

/// Fails while tracing a statement without any reference arguments.
fn reject<V>(_x: &V) -> Result<(), ProgramError> {
    Err(ProgramError::Type(TypeError::invalid("statement failed")))
}

/// Reports a trace-time error even when the branch cannot run.
fn fail<V>(_x: &V) -> Result<V, ProgramError> {
    Err(ProgramError::Type(TypeError::invalid("helper failed")))
}

/// Array projection of a live or deliberately invalid outer kernel tracer.
type Value = ProjectedValue<ArrayType, KernelTracer>;

/// Returns a live array belonging to another builder.
fn foreign(_x: &Value) -> Result<Value, ProgramError> {
    let context = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
    let value = context.lift(ArrayIrValue::Array(Array::scalar(9i32)?))?;
    Ok(ValueProjection::<ArrayType>::into_projected(value)?)
}

/// Returns a dimension disguised as an array result.
fn wrong_kind(x: &Value) -> Result<Value, ProgramError> {
    let dimension = x.value().context().lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
    Ok(ProjectedValue::new(dimension, x.r#type().into_owned()))
}

/// Checks that each argument keeps its own literal or cast type.
fn check_literals(i: &Value, f: &Value, x: &Value) -> Result<Value, ProgramError> {
    assert_eq!(i.r#type().as_ref(), &ArrayType::scalar(DataType::I32));
    assert_eq!(f.r#type().as_ref(), &ArrayType::scalar(DataType::F64));
    assert_eq!(x.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
    Ok(x.clone())
}

/// Keeps the first result and returns a value from another builder as the second.
fn foreign_pair(value: &Value) -> Result<(Value, Value), ProgramError> {
    Ok((value.clone(), foreign(value)?))
}

/// Misreports the element type of an otherwise valid, live array.
fn mismatched_pair(value: &Value) -> Result<(Value, Value), ProgramError> {
    let invalid = ProjectedValue::new(value.value().clone(), ArrayType::scalar(DataType::F32));
    Ok((value.clone(), invalid))
}

/// Produces a tracer with the right type and builder but no live atom.
fn poisoned(value: &Value) -> Result<Value, ProgramError> {
    let tracer = value.value();
    let invalid = KernelTracer::new(tracer.context().clone(), TracerState::Poison, tracer.r#type().into_owned());
    Ok(ProjectedValue::new(invalid, value.r#type().into_owned()))
}

/// Returns a live array from another builder after writing the destination.
fn write_and_return_foreign(destination: &mut impl KernelWrite<Value>, value: &Value) -> Result<Value, ProgramError> {
    destination.store(value)?;
    foreign(value)
}

/// Returns both inputs in reverse order and records how many times the kernel invokes this function.
fn exchange<V: Clone>(first: &V, second: &V) -> Result<(V, V), ProgramError> {
    CALLS.set(CALLS.get() + 1);
    Ok((second.clone(), first.clone()))
}

/// Fails before a tuple assignment can replace either input.
fn fail_pair<V>(_first: &V, _second: &V) -> Result<(V, V), ProgramError> {
    Err(ProgramError::Type(TypeError::invalid("pair failed")))
}

/// Wraps the same arithmetic as [`difference`] in a separate kernel launch.
#[kernel(crate = "ryft_kernels")]
fn subtract(
    #[input(data_type = I32, rank = 0)] left: &Array,
    #[input(data_type = I32, rank = 0)] right: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    output.store(left.load() - right.load());
}

/// An ordinary Rust function may invoke a generated kernel on host arrays.
fn host_difference(left: &Array, right: &Array) -> Result<Array, ProgramError> {
    subtract(left, right)
}

/// Leaves a result uninitialized to check validation of a discarded call before simplification.
#[kernel(crate = "ryft_kernels")]
fn unwritten(#[input(data_type = I32, rank = 0)] x: &Array, #[output(data_type = I32, shape = [])] y: &mut Array) {}

/// Replaces only the normalization of [`attention_softmax_block()`] with a Rust function call.
#[kernel(
    crate = "ryft_kernels",
    grid(i = queries.shape()[0].div_ceil(2)),
    requires = queries.shape()[1] == keys.shape()[1] && keys.shape()[0] == values.shape()[0],
)]
fn attention_with_helper(
    #[input(data_type = Boolean, rank = 0)] causal: &Array,
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, 0])] queries: &Array,
    #[input(data_type = F32, rank = 2)] keys: &Array,
    #[input(data_type = F32, rank = 2)] values: &Array,
    #[inout(data_type = F32, rank = 1)] row_totals: &mut Array,
    #[output(data_type = F32, shape = [queries.shape()[0], values.shape()[1]], block = [2, 2], index = [i, 0])]
    output: &mut Array,
) {
    let q = queries.load();
    let k_t = keys.load().transpose([1, 0]);
    let raw_scores = q.dot(k_t);
    let scores = if causal.load() {
        let row_index = iota_nd::<i32>([2, 2], 0);
        let column_index = iota_nd::<i32>([2, 2], 1);
        select(column_index <= row_index, raw_scores, -1.0e9f32)
    } else {
        raw_scores
    };
    let probabilities = self::softmax(scores);
    let context = probabilities.dot(values.load()).reshape([4]).reshape([2, 2]);
    output.store(context);
    let row_sum = context.sum([1]);
    let active = iota::<i32>(2) == 0;
    row_totals.atomic_accumulate_where(row_sum, active);
}

/// Exercises explicit and imported paths in nested generated modules.
mod nested {
    use ryft_core::ProgramError;
    use ryft_macros::kernel;

    use super::{count as record, identity};

    /// Shares a name with the generated entry point of every kernel definition.
    fn definition<V: Clone>(value: &V) -> Result<V, ProgramError> {
        Ok(value.clone())
    }

    /// Shadows the name of a built-in function without changing its dispatch.
    fn zeros<V: Clone>(value: &V) -> Result<V, ProgramError> {
        Ok(value.clone())
    }

    pub(super) const ROWS_SOURCE_LINE: u32 = line!() + 8;

    /// Calls a function in the parent module and a local function with a built-in name.
    #[kernel(crate = "ryft_kernels")]
    pub(super) fn rows(
        #[input(data_type = F32, rank = 2)] x: &Array,
        #[output(data_type = F32, shape = [2, 2])] y: &mut Array,
    ) {
        let weights = super::softmax(x.load());
        y.store(self::zeros(weights));
    }

    /// Keeps the built-in when an ordinary Rust function has the same name.
    #[kernel(crate = "ryft_kernels")]
    pub(super) fn fill(#[output(data_type = F32, shape = [])] y: &mut Array) {
        let identity = zeros::<f32>([]);
        y.store(definition(self::identity(identity)));
    }

    pub(super) const BRANCH_SOURCE_LINE: u32 = line!() + 12;

    /// Stages both branches of an empty loop.
    #[kernel(crate = "ryft_kernels")]
    pub(super) fn branched(
        #[input(data_type = F32, rank = 2)] x: &Array,
        #[output(data_type = F32, shape = [2, 2])] y: &mut Array,
    ) {
        let mut state = x.load();
        for i in 0..0 {
            state = if i == 0 {
                let recorded = record(state);
                crate::kernels::helpers::softmax(recorded)
            } else {
                let recorded = record(state);
                super::softmax(recorded)
            };
        }
        y.store(state);
    }
}

#[test]
fn test_kernel_helper_attention() {
    let flag = ArrayType::scalar(DataType::Boolean);
    let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
    let rows = ArrayType::new_static(DataType::F32, [2]);
    let original = attention_softmax_block::definition(&flag, &matrix, &matrix, &matrix, &rows).unwrap();
    let helper = attention_with_helper::definition(&flag, &matrix, &matrix, &matrix, &rows).unwrap();
    original.verify().unwrap();
    helper.verify().unwrap();
    assert_eq!(helper.semantic_key().unwrap(), original.semantic_key().unwrap());

    let queries = Array::matrix(2, 2, vec![1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let keys = Array::matrix(2, 2, vec![1000.0f32, 1002.0, 1001.0, 1000.0]).unwrap();
    let values = Array::matrix(2, 2, vec![2.0f32, 4.0, 6.0, 8.0]).unwrap();
    let totals = Array::vector(vec![10.0f32, 20.0]).unwrap();
    for causal in [false, true] {
        let flag = Array::scalar(causal).unwrap();
        let reference = attention_softmax_block(&flag, &queries, &keys, &values, &totals).unwrap();
        assert_eq!(attention_with_helper(&flag, &queries, &keys, &values, &totals), Ok(reference));
    }
}

#[test]
fn test_kernel_helper_locations() {
    let x = Array::matrix(2, 2, vec![1000.0f32, 1001.0, 1002.0, 1000.0]).unwrap();
    assert_eq!(nested::rows(&x), softmax(&x));
    let definition = nested::rows::definition(&x.r#type()).unwrap();
    let instructions = definition.body().instructions();
    let locations = instructions.iter().map(|i| i.provenance().as_scope().unwrap().0.name()).collect::<Vec<_>>();
    let line = nested::ROWS_SOURCE_LINE;
    assert_eq!(locations.len(), 9);
    let (_, origin) = instructions[0].provenance().as_scope().unwrap();
    assert_eq!(origin.as_scope().unwrap().0.name(), format!("{}:{line}:38", file!()));
    assert_eq!(locations[..8], vec![format!("{}:{line}:23", file!()); 8]);
    assert_eq!(locations[8], format!("{}:{}:9", file!(), line + 1));
    assert!(instructions[8].provenance().as_scope().unwrap().1.is_unknown());
}

#[test]
fn test_kernel_helper_nested() {
    let x = Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    CALLS.set(0);
    let definition = nested::branched::definition(&x.r#type()).unwrap();
    assert_eq!(CALLS.get(), 2);
    definition.verify().unwrap();
    let locations = definition
        .body()
        .regions()
        .iter()
        .flat_map(|region| region.instructions())
        .filter(|instruction| instruction.operation().name() == EXP_OPERATION_NAME)
        .map(|instruction| instruction.provenance().as_scope().unwrap().0.name())
        .collect::<Vec<_>>();
    let line = nested::BRANCH_SOURCE_LINE;
    assert_eq!(locations, [line, line + 3].map(|line| format!("{}:{line}:17", file!())));
    assert_eq!(nested::branched(&x), Ok(x));
}

#[test]
fn test_kernel_helper_evaluation_order() {
    /// Reads the replacement after swapping the old value out of the input.
    #[kernel(crate = "ryft_kernels")]
    fn swap(#[inout(data_type = I32, rank = 0)] x: &mut Array, #[output(data_type = I32, shape = [])] y: &mut Array) {
        y.store(difference(x.swap(7), x.load()));
    }

    let input = Array::scalar(12i32).unwrap();
    assert_eq!(swap(&input), Ok((Array::scalar(7i32).unwrap(), Array::scalar(5i32).unwrap())));

    /// Passes a value read from initialized scratch storage.
    #[kernel(crate = "ryft_kernels")]
    fn scratch_copy(
        #[input(data_type = I32, rank = 0)] x: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        let scratch = scratch::<i32>([]);
        scratch.store(x.load());
        y.store(identity(scratch.load()));
    }

    assert_eq!(scratch_copy(&input), Ok(input));
}

#[test]
fn test_kernel_helper_error_propagation() {
    /// Calls the failing function in the unselected branch.
    #[kernel(crate = "ryft_kernels")]
    fn branch(
        #[input(data_type = Boolean, rank = 0)] flag: &Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        if flag.load() {
            y.store(1);
        } else {
            y.store(fail(2));
        }
    }

    /// Calls the failing function in an empty loop.
    #[kernel(crate = "ryft_kernels")]
    fn empty(#[output(data_type = I32, shape = [])] y: &mut Array) {
        y.store(0);
        for i in 0..0 {
            fail(i);
        }
    }

    /// Statements after the failed assignment must never see partially updated bindings.
    #[kernel(crate = "ryft_kernels")]
    fn assignment(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let mut first = 1;
        let mut second = 2;
        (first, second) = fail_pair(first, second);
        output.store(count(first + second));
    }

    CALLS.set(0);
    let failure = ProgramError::Type(TypeError::invalid("pair failed"));
    assert_eq!(assignment::definition().map(|_| ()), Err(KernelError::Program(failure)));
    assert_eq!(CALLS.get(), 0);
    let error = ProgramError::Type(TypeError::invalid("helper failed"));
    assert_eq!(branch(&Array::scalar(true).unwrap()), Err(ProgramError::custom(KernelError::Program(error.clone()))));
    assert_eq!(empty::definition().map(|_| ()), Err(KernelError::Program(error)));
}

#[test]
fn test_kernel_helper_discarded_print() {
    /// Discards the result of a print.
    #[kernel(crate = "ryft_kernels")]
    fn log(#[output(data_type = I32, shape = [])] y: &mut Array) {
        echo(1);
        y.store(2);
    }

    let definition = log::definition().unwrap();
    let effects = EffectClasses::single(EffectClass::OrderedIo).union(EffectClasses::single(EffectClass::OrderedState));
    assert_eq!(definition.verify().unwrap().effects().classes(), effects);
}

#[test]
fn test_kernel_helper_statements() {
    /// Each statement runs once. The two arguments to `replace` must observe the swap in source order.
    #[kernel(crate = "ryft_kernels")]
    fn statements(
        #[inout(data_type = I32, rank = 0)] x: &mut Array,
        #[output(data_type = I32, shape = [])] y: &mut Array,
    ) {
        record(x.load());
        count(x.load());
        write(&mut y, 0);
        replace(&mut y, x.swap(7), x.load());
    }

    CALLS.set(0);
    let input = Array::scalar(12i32).unwrap();
    assert_eq!(statements(&input), Ok((Array::scalar(7i32).unwrap(), Array::scalar(5i32).unwrap())));
    assert_eq!(CALLS.get(), 4);
}

#[test]
fn test_kernel_helper_statement_errors() {
    /// Neither the following call nor the store can run after a failed unit result.
    #[kernel(crate = "ryft_kernels")]
    fn failed(#[output(data_type = I32, shape = [])] output: &mut Array) {
        reject(0);
        output.store(count(1));
    }

    /// A reference argument does not relax validation of discarded results.
    #[kernel(crate = "ryft_kernels")]
    fn discarded(#[output(data_type = I32, shape = [])] output: &mut Array) {
        write_and_return_foreign(&mut output, 1);
    }

    /// All members of a discarded tuple are still checked.
    #[kernel(crate = "ryft_kernels")]
    fn pair(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let (_, _) = foreign_pair(0);
        output.store(1);
    }

    CALLS.set(0);
    let failure = ProgramError::Type(TypeError::invalid("statement failed"));
    assert_eq!(failed::definition().map(|_| ()), Err(KernelError::Program(failure)));
    assert_eq!(CALLS.get(), 0);
    let foreign = KernelError::Program(ProgramError::MismatchedProgramBuilders);
    assert_eq!(discarded::definition().map(|_| ()), Err(foreign.clone()));
    assert_eq!(pair::definition().map(|_| ()), Err(foreign));
}

#[test]
fn test_kernel_helper_nested_call() {
    let call_line = line!() + 9;

    /// A callable stages its own launch when passed projected arrays.
    #[kernel(crate = "ryft_kernels")]
    fn launch(
        #[input(data_type = I32, rank = 0)] left: &Array,
        #[input(data_type = I32, rank = 0)] right: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(subtract(left.load(), right.load()));
    }

    /// A Rust helper binds the arithmetic directly in the current trace.
    #[kernel(crate = "ryft_kernels")]
    fn helper(
        #[input(data_type = I32, rank = 0)] left: &Array,
        #[input(data_type = I32, rank = 0)] right: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        output.store(difference(left.load(), right.load()));
    }

    /// The inner definition must still pass staging checks when its result is unused.
    #[kernel(crate = "ryft_kernels")]
    fn discarded(#[output(data_type = I32, shape = [])] output: &mut Array) {
        unwritten(1);
        output.store(2);
    }

    /// Discarding an array result does not remove the nested body's reference effects.
    #[kernel(crate = "ryft_kernels")]
    fn unused(#[output(data_type = I32, shape = [])] output: &mut Array) {
        subtract(7, 2);
        output.store(2);
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let definition = launch::definition(&scalar, &scalar).unwrap();
    let region = definition.body().entry_region_ref();
    let error = KernelInitializationError::UnsupportedOperation {
        operation: KERNEL_CALL_OPERATION_NAME,
        instruction: InstructionId::new(region.id(), 2),
    };
    assert_eq!(definition.verify().map(|_| ()), Err(error));
    let (_, call) = region.instructions()[2].provenance().as_scope().unwrap();
    assert_eq!(call.as_scope().unwrap().0.name(), format!("{}:{call_line}:22", file!()));
    let unused = unused::definition().unwrap();
    assert_eq!(
        unused.verify().map(|_| ()),
        Err(KernelInitializationError::UnsupportedOperation {
            operation: KERNEL_CALL_OPERATION_NAME,
            instruction: InstructionId::new(unused.body().entry_region_ref().id(), 0),
        }),
    );
    let inner = KernelInitializationError::IncompleteBody { parameter: 1 };
    assert_eq!(discarded::definition().map(|_| ()), Err(KernelError::Program(ProgramError::custom(inner))));

    let original = subtract::definition(&scalar, &scalar).unwrap();
    let extracted = helper::definition(&scalar, &scalar).unwrap();
    extracted.verify().unwrap();
    assert_eq!(extracted.semantic_key().unwrap(), original.semantic_key().unwrap());
    let left = Array::scalar(12i32).unwrap();
    let right = Array::scalar(7i32).unwrap();
    assert_eq!(host_difference(&left, &right), Ok(Array::scalar(5i32).unwrap()));
    assert_eq!(helper(&left, &right), host_difference(&left, &right));
}

#[test]
fn test_kernel_helper_unknown_reference() {
    /// A static branch may replace a reference with an array. Projection still checks the actual tracer.
    #[kernel(crate = "ryft_kernels")]
    fn joined<const LOAD: usize>(
        #[input(data_type = I32, rank = 0)] x: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut argument = x;
        #[specialize]
        if LOAD == 1 {
            argument = x.load();
        }
        output.store(identity(argument));
    }

    let value = Array::scalar(17i32).unwrap();
    assert_eq!(joined::<1, _>(&value), Ok(value));
    let scalar = ArrayType::scalar(DataType::I32);
    let error = TypeError::invalid("expected array type but got reference type");
    assert_eq!(joined::definition::<0>(&scalar).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}

#[test]
fn test_kernel_helper_loop_index() {
    /// Returns the last rank-0 loop index.
    #[kernel(crate = "ryft_kernels")]
    fn last(#[output(data_type = I64, shape = [])] y: &mut Array) {
        let mut result = 0i64;
        for i in 0..3 {
            result = identity(i);
        }
        y.store(result);
    }

    assert_eq!(last::<Array>(), Ok(Array::scalar(2i64).unwrap()));
}

#[test]
fn test_kernel_helper_uninitialized_scratch() {
    /// Reads a scratch allocation before writing to it.
    #[kernel(crate = "ryft_kernels")]
    fn uninitialized(#[output(data_type = I32, shape = [])] y: &mut Array) {
        let scratch = scratch::<i32>([]);
        y.store(identity(scratch.load()));
    }

    let definition = uninitialized::definition().unwrap();
    let region = definition.body().entry_region_ref().id();
    let error = KernelInitializationError::UninitializedRead {
        instruction: InstructionId::new(region, 1),
        root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
    };
    assert_eq!(definition.verify().map(|_| ()), Err(error.clone()));
    assert_eq!(uninitialized::<Array>(), Err(ProgramError::custom(error)));
}

#[test]
fn test_kernel_helper_name_resolution() {
    assert_eq!(nested::fill::<Array>(), Ok(Array::scalar(0.0f32).unwrap()));
}

#[test]
fn test_kernel_helper_discarded_result() {
    /// Discards the result from a foreign builder.
    #[kernel(crate = "ryft_kernels")]
    fn other_builder(#[output(data_type = I32, shape = [])] y: &mut Array) {
        foreign(0);
        y.store(1);
    }

    /// Discards a helper result whose underlying tracer is a dimension.
    #[kernel(crate = "ryft_kernels")]
    fn dimension(#[output(data_type = I32, shape = [])] y: &mut Array) {
        wrong_kind(0);
        y.store(1);
    }

    /// A wildcard still requires a valid array from the current builder.
    #[kernel(crate = "ryft_kernels")]
    fn discarded_member(#[output(data_type = I32, shape = [])] y: &mut Array) {
        let (kept, _) = foreign_pair(0);
        y.store(kept);
    }

    /// Assignment must also check the discarded projection's type against its underlying staged array.
    #[kernel(crate = "ryft_kernels")]
    fn mismatched_member(#[output(data_type = I32, shape = [])] y: &mut Array) {
        let mut kept = 0;
        (kept, _) = mismatched_pair(kept);
        y.store(kept);
    }

    /// Discards a poisoned value belonging to the active builder.
    #[kernel(crate = "ryft_kernels")]
    fn poison(#[output(data_type = I32, shape = [])] y: &mut Array) {
        poisoned(0);
        y.store(1);
    }

    assert_eq!(poison::definition().map(|_| ()), Err(KernelError::Program(ProgramError::PoisonedValue)));
    let error = TypeError::invalid("kernel helper result type does not match its staged value");
    assert_eq!(mismatched_member::definition().map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
    assert_eq!(
        discarded_member::definition().map(|_| ()),
        Err(KernelError::Program(ProgramError::MismatchedProgramBuilders)),
    );
    assert_eq!(
        other_builder::definition().map(|_| ()),
        Err(KernelError::Program(ProgramError::MismatchedProgramBuilders)),
    );
    let error = TypeError::invalid("expected array type but got dimension type");
    assert_eq!(dimension::definition().map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}

#[test]
fn test_kernel_helper_literals() {
    /// Passes three scalar values of different element types.
    #[kernel(crate = "ryft_kernels")]
    fn literals(#[output(data_type = F32, shape = [])] y: &mut Array) {
        y.store(check_literals(1, 2.0, 3 as f32));
    }

    assert_eq!(literals::<Array>(), Ok(Array::scalar(3.0f32).unwrap()));
}

#[test]
fn test_kernel_helper_tuple_results() {
    /// Carries both outputs through a condition inside a loop. The second iteration leaves both untouched.
    #[kernel(crate = "ryft_kernels")]
    fn rotate(
        #[input(data_type = Boolean, rank = 0)] enabled: &Array,
        #[output(data_type = I32, shape = [])] first: &mut Array,
        #[output(data_type = I32, shape = [])] second: &mut Array,
    ) {
        let (mut left, mut right) = exchange(3, 7);
        for index in 0..2 {
            if enabled.load() & (index == 0) {
                (left, right) = exchange(left, right);
            }
        }
        first.store(left);
        second.store(right);
    }

    CALLS.set(0);
    let definition = rotate::definition(&ArrayType::scalar(DataType::Boolean)).unwrap();
    assert_eq!(CALLS.get(), 2);
    definition.verify().unwrap();
    let left = Array::scalar(3i32).unwrap();
    let right = Array::scalar(7i32).unwrap();
    assert_eq!(rotate(&Array::scalar(false).unwrap()), Ok((right.clone(), left.clone())));
    assert_eq!(rotate(&Array::scalar(true).unwrap()), Ok((left, right)));
}

#[test]
fn test_kernel_helper_dimensions() {
    /// Carries a helper result out of a specialized branch and uses it as a tile index and in arithmetic.
    #[kernel(crate = "ryft_kernels", grid(group = 2))]
    fn windows(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [group])] output: &mut Array,
    ) {
        let tiles = input.tiles([1]).pad(0);
        let size: Dimension = 3;
        let offset: Dimension = 1;

        #[specialize]
        let first = if input.shape()[0] >= 6 { window_index(group, size, offset) } else { group };
        let index: Dimension = first;
        identity(index);
        output.store(tiles.load([first]) * 10 + tiles.load([index + 1]));
    }

    let input = Array::vector((1..=6).collect::<Vec<i32>>()).unwrap();
    assert_eq!(windows(&input), Ok(Array::vector(vec![23i32, 56]).unwrap()));
    let short = Array::vector(vec![1i32, 2]).unwrap();
    assert_eq!(windows(&short), Ok(Array::vector(vec![12i32, 20]).unwrap()));

    /// Declares an array as a dimension.
    #[kernel(crate = "ryft_kernels")]
    fn mismatched(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let index: Dimension = identity(1);
        output.store(index as i32);
    }

    let error = TypeError::invalid("expected dimension type but got array type");
    assert_eq!(mismatched::definition().map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}
