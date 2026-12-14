use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels")]
fn missing(#[output(data_type = I32, shape = [])] output: &mut Array) {
    while true {}
}

#[kernel(crate = "ryft_kernels")]
fn empty(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound()]
    while true {}
}

#[kernel(crate = "ryft_kernels")]
fn duplicate(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    #[bound(2)]
    while true {}
}

#[kernel(crate = "ryft_kernels")]
fn conflicting(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    #[unroll]
    while true {}
}

#[kernel(crate = "ryft_kernels")]
fn misplaced(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(2)]
    for i in 0..1 {}
}

#[kernel(crate = "ryft_kernels")]
fn runtime(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let n = 3i32;
    #[bound(n + 1)]
    while true {}
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn grid_coordinate(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(i)]
    while true {}
}

#[kernel(crate = "ryft_kernels")]
fn label(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    'outer: while false {}
}

#[kernel(crate = "ryft_kernels")]
fn pattern(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    while let Some(x) = data {}
}

#[kernel(crate = "ryft_kernels")]
fn early_exit(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    while true {
        break;
    }
}

#[kernel(crate = "ryft_kernels")]
fn skip(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    while true {
        continue;
    }
}

#[kernel(crate = "ryft_kernels")]
fn early_return(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[bound(1)]
    while true {
        return;
    }
}

#[kernel(crate = "ryft_kernels")]
fn captured_token(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let token = input.copy_to(output);
    #[bound(1)]
    while true {
        token.wait();
    }
}

fn main() {}
