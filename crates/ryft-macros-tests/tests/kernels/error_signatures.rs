use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels", schedule = [1])]
fn arguments(#[output(data_type = F32, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn escaping_reference(#[output(data_type = F32, shape = [])] output: &mut Array) -> &mut Array {
    output
}

#[kernel(crate = "ryft_kernels")]
fn generic_array(#[output(data_type = F32, shape = [])] output: &mut Array<f32>) {}

#[kernel(crate = "ryft_kernels")]
fn unannotated(input: &Array, #[output(data_type = F32, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn mutable_input(
    #[input(data_type = F32, rank = 1)] input: &mut Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn missing_output(#[input(data_type = F32, rank = 1)] input: &Array) {}

#[kernel(crate = "ryft_kernels", grid(i = 2, i = 3))]
fn duplicate_axis(#[output(data_type = F32, shape = [2])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(output = 2))]
fn colliding_axis(#[output(data_type = F32, shape = [2])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn grid_and_tile(#[output(data_type = F32, shape = [4], tile = [2], boundary = masked)] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn tile_and_inout(
    #[inout(data_type = F32, rank = 1)] state: &mut Array,
    #[output(data_type = F32, shape = [4], tile = [2], boundary = masked)] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn immutable_inout(#[inout(data_type = F32, rank = 1)] state: &Array) {}

#[kernel(crate = "ryft_kernels")]
fn mutable_prefetch(
    #[prefetch(data_type = I32)] offset: &mut Array,
    #[output(data_type = F32, shape = [2])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn independent_errors<T>(
    #[input(data_type = F32, ranks = 1)] input: &Array,
    #[output(data_type = F32, shapes = [1])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn lifetime<'a>(#[output(data_type = I32, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn signed_size<const WIDTH: i32>(#[output(data_type = I32, shape = [WIDTH])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn default_size<const WIDTH: usize = 4>(#[output(data_type = I32, shape = [WIDTH])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn default_element<T: ArrayElement = f32>(#[output(data_type = T, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn generated_names<__KernelValue: ArrayElement, const __kernel_width: usize>(
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
}

#[kernel(crate = "ryft_kernels")]
fn built_in_name<F32: ArrayElement>(#[output(data_type = F32, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn invalid_bound<T: Clone>(#[output(data_type = T, shape = [])] output: &mut Array) {}

#[kernel(crate = "ryft_kernels")]
fn unrelated_bound<T: ArrayElement>(#[output(data_type = T, shape = [])] output: &mut Array)
where
    Array: Clone,
{
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn generic_grid_axis<const i: usize>(#[output(data_type = I32, shape = [i])] output: &mut Array) {}

fn main() {}
