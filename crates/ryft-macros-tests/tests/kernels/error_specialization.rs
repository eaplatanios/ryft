use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels")]
fn duplicate(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    #[specialize]
    if true {
        output.store(0);
    }
}

#[kernel(crate = "ryft_kernels")]
fn arguments(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll(2, 3)]
    for i in 0..2 {
        output.store(0);
    }
}

#[kernel(crate = "ryft_kernels")]
fn misplaced(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll]
    if true {
        output.store(0);
    }
}

#[kernel(crate = "ryft_kernels")]
fn initializer(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    let x = 1;
    output.store(x);
}

#[kernel(crate = "ryft_kernels")]
fn missing_else(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    let x = if true {
        1
    };
    output.store(x);
}

#[kernel(crate = "ryft_kernels")]
fn missing_value(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    let x = if false {
        1;
    } else {
        2
    };
    output.store(x);
}

#[kernel(crate = "ryft_kernels")]
fn staged_predicate(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let enabled = true;
    #[specialize]
    if enabled {
        output.store(1);
    }
}

#[kernel(crate = "ryft_kernels", grid(i = 2))]
fn coordinate(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll]
    for j in 0..i + 1 {
        output.store(1);
    }
}

#[kernel(crate = "ryft_kernels", grid(i = 1))]
fn prefetch(#[prefetch(data_type = I32)] count: &Array, #[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    if count > 0 {
        output.store(1);
    }
}

#[kernel(crate = "ryft_kernels")]
fn inclusive(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll]
    for i in 0..=2 {
        output.store(0);
    }
}

#[kernel(crate = "ryft_kernels")]
fn staged_index(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll]
    for i in 0..1 {
        output.store(i);
    }
}

#[kernel(crate = "ryft_kernels")]
fn shadowing(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[unroll]
    for i in 0..1 {
        let i = 1;
        output.store(i);
    }
}

#[kernel(crate = "ryft_kernels")]
fn escaped_scratch(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let mut value = 0;
    #[unroll]
    for i in 0..2 {
        value = scratch::<i32>([]);
    }
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn escaped_token(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    #[specialize]
    let value = if true { 0 } else { input.copy_to(output) };
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn escaped_reference(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    #[specialize]
    let value = if true { input } else { input.load() };
    output.store(value);
}

#[kernel(crate = "ryft_kernels")]
fn tuple_local(#[output(data_type = I32, shape = [])] output: &mut Array) {
    #[specialize]
    let (x, y) = if true { (1, 2) } else { (2, 1) };
    output.store(x);
}

fn main() {}
