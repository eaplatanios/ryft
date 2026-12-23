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
fn scalar_missing_type(#[output(data_type = U32, shape = [])] output: &mut Array) {
    output.store(scalar(3));
}

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn scalar_coordinate(#[output(data_type = U32, shape = [])] output: &mut Array) {
    output.store(scalar::<u32>(i));
}

#[kernel(crate = "ryft_kernels")]
fn scalar_staged_input(
    #[input(data_type = U32, rank = 0)] input: &Array,
    #[output(data_type = U32, shape = [])] output: &mut Array,
) {
    let value = input.load();
    output.store(scalar::<u32>(2 * value));
}

#[kernel(crate = "ryft_kernels")]
fn scalar_invalid_axis(
    #[input(data_type = U32, rank = 1)] input: &Array,
    #[output(data_type = U32, shape = [])] output: &mut Array,
) {
    output.store(scalar::<u32>(input.shape()[1]));
}

#[kernel(crate = "ryft_kernels")]
fn dynamic_argmax_axis(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    output.store(input.load().argmax(input.shape()[0]));
}

#[kernel(crate = "ryft_kernels")]
fn malformed_dot_axes(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
) {
    output.store(input.load().dot(input.load(), contracting = ([1], [axis])));
}

#[kernel(crate = "ryft_kernels")]
fn unknown_dot_option(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
) {
    output.store(input.load().dot(input.load(), batching = ([0], [0])));
}

#[kernel(crate = "ryft_kernels")]
fn duplicate_dot_option(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
) {
    output.store(input.load().dot(input.load(), precision = HIGH, precision = HIGHEST));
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
fn tile_window_mask(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = Boolean, shape = [1])] output: &mut Array,
) {
    let tiles = input.tiles([1]).pad(0.0);
    output.store(tiles.window_mask());
}

#[kernel(crate = "ryft_kernels")]
fn tile_copy_source(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [1])] output: &mut Array,
) {
    let tiles = input.tiles([1]).pad(0.0);
    let token = tiles.copy_to(output);
    token.wait();
}

#[kernel(crate = "ryft_kernels")]
fn tile_copy_destination(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [1])] output: &mut Array,
) {
    let tiles = output.tiles([1]);
    let token = input.copy_to(tiles);
    token.wait();
}

#[kernel(crate = "ryft_kernels")]
fn read_only_copy_destination(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[inout(data_type = F32, rank = 1)] state: &mut Array,
) {
    let row = input.index(0, 0);
    let token = state.slice([0..1]).copy_to(row.slice([0..1]));
    token.wait();
}

#[kernel(crate = "ryft_kernels")]
fn malformed_nested_slice(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [1])] output: &mut Array,
) {
    let head = input.slice([0..2]);
    output.store(head.slice([0..=1]).load());
}

#[kernel(crate = "ryft_kernels")]
fn read_only_tile_store(
    #[input(data_type = I32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    let row = input.index(0, 0);
    let tiles = row.tiles([2]);
    tiles.store([0], ones::<i32>([2]));
    output.store(row.load());
}

#[kernel(crate = "ryft_kernels")]
fn incorrect_tile_rank(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    let tiles = input.tiles([2]);
    output.store(tiles.load([0, 0]));
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn masked_index_load(
    #[input(data_type = I32, rank = 2, block = [1, 2], index = [i, 0], boundary = masked)] input: &Array,
    #[output(data_type = I32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
    let row = input.slice([.., ..]).index(0, 0);
    output.store(row.slice([..]).load());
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

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn invalid_offset_suffix(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store((i + 1typo) as i32);
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn invalid_comparison_suffix(#[output(data_type = Boolean, shape = [])] output: &mut Array) {
    output.store(i == 1typo);
}

#[kernel(crate = "ryft_kernels")]
fn invalid_reduction_axis_suffix(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load().sum_keep_dims([0typo]));
}

#[kernel(crate = "ryft_kernels")]
fn invalid_signed_axis_suffix(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load().argmax(-1typo));
}

#[kernel(crate = "ryft_kernels")]
fn negative_axis(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load().reverse([-1]));
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn staged_axis<const AXIS: usize>(#[inout(data_type = I32, rank = 2)] state: &mut Array) {
    state.store(state.load().transpose([AXIS, i]));
}

#[kernel(crate = "ryft_kernels")]
fn cross_region_wait(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let token = input.copy_to(output);
    if true {
        token.wait();
    }
}

#[kernel(crate = "ryft_kernels")]
fn read_only_store(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    #[specialize]
    if false {
        input.store(0);
    }
    output.store(input.load());
}

#[kernel(crate = "ryft_kernels")]
fn read_only_store_where(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let first = input.index(0, 0);
    first.store_where(1, true);
    output.store(first.load());
}

#[kernel(crate = "ryft_kernels")]
fn read_only_swap(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let alias = input;
    output.store(alias.dynamic_index(0, 0).swap(1));
}

#[kernel(crate = "ryft_kernels")]
fn read_only_swap_where(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let view = input.slice([..]);
    output.store(view.index(0, 0).swap_where(1, true, 0));
}

#[kernel(crate = "ryft_kernels")]
fn read_only_accumulate(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    #[unroll]
    for i in 0..0 {
        input.index(0, i).accumulate(1);
    }
    output.store(0);
}

#[kernel(crate = "ryft_kernels")]
fn read_only_atomic(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let mut alias = input;
    let selected = alias.index(0, 0);
    alias = scratch::<i32>([1]);
    selected.atomic_accumulate(1);
    output.store(0);
}

#[kernel(crate = "ryft_kernels")]
fn read_only_atomic_where(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let row = input.slice([..]);
    row.index(0, 0).atomic_accumulate_where(1, true);
    output.store(0);
}

#[kernel(crate = "ryft_kernels")]
fn wait_on_reference(#[inout(data_type = I32, rank = 0)] state: &mut Array) {
    state.wait();
}

#[kernel(crate = "ryft_kernels")]
fn read_token(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let token = input.copy_to(output);
    token.load();
    token.wait();
}

fn main() {}
