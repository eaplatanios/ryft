use ryft_core::{ArrayType, ProgramError, ProjectedValue, ReferenceType};
use ryft_macros::kernel;

fn duplicate<V: Clone>(value: &V) -> Result<(V, V), ProgramError> {
    Ok((value.clone(), value.clone()))
}

fn infallible<V: Clone>(value: &V) -> V {
    value.clone()
}

#[kernel(crate = "ryft_kernels")]
fn misspelled(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(duplciate(1));
}

#[kernel(crate = "ryft_kernels")]
fn constructor(#[output(data_type = F32, shape = [4])] output: &mut Array) {
    output.store(zeross::<f32>([4]));
}

#[kernel(crate = "ryft_kernels")]
fn missing_input(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(empty());
}

#[kernel(crate = "ryft_kernels")]
fn computed(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(factory()(1));
}

#[kernel(crate = "ryft_kernels")]
fn closure(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store((|value| value)(1));
}

#[kernel(crate = "ryft_kernels")]
fn reserved(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(self::__kernel_function(1));
}

#[kernel(crate = "ryft_kernels")]
fn shadowed_helper(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let duplicate = 1;
    let (value, _) = duplicate(duplicate);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn wrong_result(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(infallible(1));
}

#[kernel(crate = "ryft_kernels")]
fn wrong_count(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (value, _, _) = duplicate(1);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn repeated_binding(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (value, r#value) = duplicate(1);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn nested_binding(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (value, (_, _)) = duplicate(1);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn shadowed_binding(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let value = 1;
    let (_, value) = duplicate(value);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn repeated_assignment(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let mut value = 1;
    (value, value) = duplicate(value);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn immutable_assignment(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (mut first, second) = duplicate(1);
    (first, second) = duplicate(first);
    output.store(first);
}

#[kernel(crate = "ryft_kernels")]
fn nested_assignment(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (mut first, mut second) = duplicate(1);
    (first, (second, _)) = duplicate(first);
    output.store(first);
}

#[kernel(crate = "ryft_kernels")]
fn builtin_tuple(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (first, _) = zeros::<i32>([]);
    output.store(first);
}

#[kernel(crate = "ryft_kernels")]
fn mutable_input(#[input(data_type = I32, rank = 0)] x: &Array, #[output(data_type = I32, shape = [])] y: &mut Array) {
    change(&mut x);
    y.store(0);
}

#[kernel(crate = "ryft_kernels")]
fn mutable_view(#[input(data_type = I32, rank = 1)] x: &Array, #[output(data_type = I32, shape = [])] y: &mut Array) {
    let first = x.index(0, 0);
    change(&mut first);
    y.store(0);
}

#[kernel(crate = "ryft_kernels")]
fn borrow_token(#[input(data_type = I32, rank = 0)] x: &Array, #[output(data_type = I32, shape = [])] y: &mut Array) {
    let token = x.copy_to(y);
    read(&token);
    token.wait();
}

fn escape<T>(value: &T) -> Result<&T, ProgramError> {
    Ok(value)
}

#[kernel(crate = "ryft_kernels")]
fn escaping_borrow(
    #[input(data_type = I32, rank = 0)] x: &Array,
    #[output(data_type = I32, shape = [])] y: &mut Array,
) {
    let escaped = escape(&x);
    y.store(escaped);
}

#[kernel(crate = "ryft_kernels")]
fn single_binding(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (value,) = duplicate(1);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn single_assignment(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let mut value = 0;
    (value,) = duplicate(value);
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn discarded_tuple(#[output(data_type = I32, shape = [])] output: &mut Array) {
    duplicate(1);
    output.store(1);
}

#[kernel(crate = "ryft_kernels")]
fn discarded_borrow(#[output(data_type = I32, shape = [])] output: &mut Array) {
    escape(&output);
    output.store(1);
}

fn host_number<V>(_input: &V) -> Result<i32, ProgramError> {
    Ok(1)
}

#[kernel(crate = "ryft_kernels")]
fn discarded_host_number(#[output(data_type = I32, shape = [])] output: &mut Array) {
    host_number(1);
    output.store(1);
}

fn identity<V: Clone>(value: &V) -> Result<V, ProgramError> {
    Ok(value.clone())
}

#[kernel(crate = "ryft_kernels")]
fn unborrowed_output(#[output(data_type = I32, shape = [])] output: &mut Array) {
    identity(output);
}

#[kernel(crate = "ryft_kernels")]
fn unborrowed_alias(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let alias = input;
    #[specialize]
    if false {
        let value = identity(alias);
        output.store(value);
    }
}

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn unborrowed_masked_input(
    #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    identity(input);
}

#[kernel(crate = "ryft_kernels")]
fn unborrowed_view(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let first = state.index(0, 0);
    identity(first);
}

#[kernel(crate = "ryft_kernels")]
fn unborrowed_scratch(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let temporary = scratch::<i32>([]);
    identity(temporary);
}

#[kernel(crate = "ryft_kernels")]
fn unnamed_scratch(#[output(data_type = I32, shape = [])] output: &mut Array) {
    identity(scratch::<i32>([]));
}

#[kernel(crate = "ryft_kernels")]
fn unborrowed_token(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let pending = input.copy_to(output);
    identity(pending);
    pending.wait();
}

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn borrowed_dimension(#[output(data_type = I32, shape = [1], block = [1], index = [i])] output: &mut Array) {
    identity(&i);
}

const WIDTH: usize = 2;

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn unannotated_dimension(#[output(data_type = I32, shape = [1], block = [1], index = [i])] output: &mut Array) {
    let index = identity(i);
    output.store(((index * WIDTH) as i32).broadcast([1], []));
}

#[kernel(crate = "ryft_kernels")]
fn annotated_array(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let value: Array = identity(1);
    output.store(value);
}

fn with_reference<V>(
    _value: &ProjectedValue<ArrayType, V>,
) -> Result<(ProjectedValue<ArrayType, V>, ProjectedValue<ReferenceType<ArrayType>, V>), ProgramError> {
    Err(ProgramError::PoisonedValue)
}

#[kernel(crate = "ryft_kernels")]
fn discarded_reference(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let (value, _) = with_reference(1);
    output.store(value);
}

fn main() {}
