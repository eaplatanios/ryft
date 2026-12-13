use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels")]
fn host_loop(#[output(data_type = F32, shape = [])] output: &mut Array) {
    loop {
        output.store(0.0f32);
    }
}

#[kernel(crate = "ryft_kernels")]
fn attribute(#[output(data_type = F32, shape = [])] output: &mut Array) {
    #[cfg(any())]
    output.store(0.0f32);
}

#[kernel(crate = "ryft_kernels")]
fn shadowing(
    #[input(data_type = F32, rank = 0)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let input = input.load();
    output.store(input);
}

#[kernel(crate = "ryft_kernels")]
fn dynamic_axes(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    output.store(input.load().sum([input.shape()[0]]));
}

#[kernel(crate = "ryft_kernels")]
fn helper(#[output(data_type = F32, shape = [2])] output: &mut Array) {
    output.store(helpers::zeros::<f32>([2]));
}

#[kernel(crate = "ryft_kernels")]
fn untiled_coordinates(#[output(data_type = F32, shape = [2])] output: &mut Array) {
    let [block] = output.tile_index();
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn masked_load(
    #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
    #[output(data_type = F32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
    output.store(input.load());
}

#[kernel(crate = "ryft_kernels")]
fn short_circuit(
    #[input(data_type = Boolean, rank = 1)] left: &Array,
    #[input(data_type = Boolean, rank = 1)] right: &Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] output: &mut Array,
) {
    output.store(left.load() && right.load());
}

#[kernel(crate = "ryft_kernels")]
fn unknown_capability(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load().softplus());
}

#[kernel(crate = "ryft_kernels")]
fn capability_arity(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load_or());
}

#[kernel(crate = "ryft_kernels")]
fn slice_window_mask(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = Boolean, shape = [1])] output: &mut Array,
) {
    output.store(input.slice([0..1]).window_mask());
}

#[kernel(crate = "ryft_kernels")]
fn nested_slice(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [1])] output: &mut Array,
) {
    let head = input.slice([0..2]);
    output.store(head.slice([0..1]).load());
}

#[kernel(crate = "ryft_kernels")]
fn raw_shadowing(
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [1])] output: &mut Array,
) {
    let source = first;
    let element = source.slice([0..1]);
    let r#source = second;
    output.store(element.load());
}

#[kernel(crate = "ryft_kernels")]
fn raw_shadowed(
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [1])] output: &mut Array,
) {
    let r#source = first;
    let element = r#source.slice([0..1]);
    let source = second;
    output.store(element.load());
}

#[kernel(crate = "ryft_kernels")]
fn escaped_local(#[output(data_type = I32, shape = [])] output: &mut Array) {
    for index in 0..1 {
        let value = index as i32;
    }
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn unknown_target(#[output(data_type = I32, shape = [])] output: &mut Array) {
    missing = 1;
}

#[kernel(crate = "ryft_kernels")]
fn nested_macro(#[output(data_type = I32, shape = [1])] output: &mut Array) {
    output.store(zeros::<element!(super::Element)>([1]));
}

macro_rules! fill {
    // Forwarding a primitive type preserves Rust's type checking of its fill literal.
    ($element:ty) => {
        #[kernel(crate = "ryft_kernels")]
        fn invalid_fill(#[output(data_type = I32, shape = [1])] output: &mut Array) {
            output.store(full::<$element>([1], 1.5));
        }
    };
}

fill!(i32);

fn main() {}
