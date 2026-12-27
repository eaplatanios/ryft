use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels")]
fn duplicate_rank(
    #[input(data_type = F32, rank = 1, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn qualified_data_type(
    #[input(data_type = DataType::F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn host_shape(#[output(data_type = F32, shape = host_callback())] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn out_of_bounds_axis(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[1]])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn boundary(#[output(data_type = F32, shape = [4], tile = [2], boundary = clamped)] output: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn index_and_start(
    #[input(data_type = F32, rank = 1, block = [2], index = [i], start = [i])] input: &Array,
    #[output(data_type = F32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn index_without_block(
    #[input(data_type = F32, rank = 1, index = [i])] input: &Array,
    #[output(data_type = F32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn boundary_without_block(
    #[input(data_type = F32, rank = 1, boundary = masked)] input: &Array,
    #[output(data_type = F32, shape = [4])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels", grid(i = 2, j = 2))]
fn index_rank(
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [i])] input: &Array,
    #[output(data_type = F32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn unknown_axis(
    #[input(data_type = F32, rank = 1, block = [2], start = [j * 2])] input: &Array,
    #[output(data_type = F32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn unused_views(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let head = input.slice([0..MISSING_BOUND]);
    let tiles = input.tiles([MISSING_EXTENT]).pad(0);
    output.store(input.load());
}

#[kernel(crate = "ryft_kernels", extension = "Operation")]
fn malformed_extension(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(1);
}

#[kernel(crate = "ryft_kernels", extension = First, extension = Second)]
fn duplicate_extension(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(1);
}

#[kernel(crate = "ryft_kernels")]
fn undeclared_element(#[output(data_type = T, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(state)))]
fn symbolic_parameter(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(r#j), j = 1))]
fn symbolic_axis(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(WIDTH)))]
fn symbolic_generic<const WIDTH: usize>(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(__kernel_context)))]
fn symbolic_reserved(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(rows + 1)))]
fn symbolic_expression(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(rows)))]
fn symbolic_shape(#[output(data_type = I32, shape = [rows])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = symbolic(rows)))]
fn symbolic_scalar(#[inout(data_type = I32, rank = 0)] state: &mut Array) {
    state.store(scalar::<i32>(rows));
}

#[kernel(crate = "ryft_kernels")]
fn size_as_element<const WIDTH: usize>(#[output(data_type = WIDTH, shape = [WIDTH])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn invalid_rank_suffix(#[inout(data_type = I32, rank = 1typo)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn invalid_shape_axis_suffix(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0typo]])] output: &mut Array,
) {
    output.store(input.load());
}

const WIDTH: usize = 2;

#[kernel(crate = "ryft_kernels")]
fn hidden_constant(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [WIDTH])] output: &mut Array,
) {
    let WIDTH = input.slice([0..2]);
    output.store(zeros::<f32>([WIDTH]));
}

#[kernel(crate = "ryft_kernels")]
fn hidden_in_tile_shape(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let WIDTH = state.tiles([1]).pad(0);
    let tiles = state.tiles([1 + WIDTH.min(2)]).pad(0);
}

#[kernel(crate = "ryft_kernels")]
fn hidden_in_alignment(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let WIDTH = state.index(0, 0);
    let scratch = scratch_aligned::<i32>([1], 2 * WIDTH);
}

#[kernel(crate = "ryft_kernels")]
fn hidden_in_broadcast(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let WIDTH = state.slice([..]);
    #[specialize]
    if false {
        state.store(state.load().broadcast([r#WIDTH], [0]));
    }
}

#[kernel(crate = "ryft_kernels")]
fn hidden_const_axis<const AXIS: usize>(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let AXIS = state.slice([..]);
    state.store(state.load().sum_keep_dims([AXIS]));
}

#[kernel(crate = "ryft_kernels")]
fn hidden_shape_axis<const AXIS: usize>(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let AXIS = state.slice([..]);
    state.store(ones::<i32>([state.shape()[AXIS]]));
}

#[kernel(crate = "ryft_kernels")]
fn staged_size(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let size = state.index(0, 0).load();
    state.store(iota::<i32>(size + 1));
}

#[kernel(crate = "ryft_kernels")]
fn scratch_size(#[output(data_type = I32, shape = [2])] output: &mut Array) {
    let scratch = scratch::<i32>([2]);
    output.store(zeros::<i32>([scratch]));
}

#[kernel(crate = "ryft_kernels")]
fn token_size(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    let token = input.copy_to(output);
    let data = scratch::<i32>([token]);
    token.wait();
}

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn dimension_alias(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let coordinate = i;
    state.store(state.load().reshape([coordinate]));
}

#[kernel(inline, crate = "ryft_kernels")]
fn inline_extent(input: &Array) -> Array {
    ones::<i32>([input])
}

#[kernel(crate = "ryft_kernels", grid(task = cyclic(2)))]
fn missing_rounds(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(task = parallel(cyclic(2, 3))))]
fn nested_policy(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(task = cyclic(2, 3, task)))]
fn dynamic_chunk(#[inout(data_type = I32, rank = 1)] state: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = prefetch(count, 4)))]
fn ordinary_input(
    #[input(data_type = U32, rank = 0)] count: &Array,
    #[inout(data_type = I32, rank = 1)] state: &mut Array,
) {
}

fn main() {}
