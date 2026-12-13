use ryft_macros::kernel;

#[kernel(inline, grid(i = 1), requires = true, extension = Family)]
fn launch(x: &Array) -> Array {
    x
}

#[kernel(inline, inline)]
fn duplicate(x: &Array) -> Array {
    x
}

#[kernel(inline)]
async fn asynchronous(x: &Array) -> Array {
    x
}

#[kernel(inline)]
fn empty() -> Array {
    zeros::<i32>([])
}

#[kernel(inline)]
fn parameters(
    #[input(data_type = F32, rank = 1, block = [2], index = [0])] input: &Array,
    #[output(data_type = F32, shape = [2])] output: &mut Array,
    mutable: &mut Array,
    owned: Array,
) -> Array {
    input
}

#[kernel(inline)]
fn collision<__KernelContext: ArrayElement, const N: usize>(N: &Array) -> Array {
    N
}

#[kernel(inline)]
fn unit(x: &Array) {
    x
}

#[kernel(inline)]
fn missing(x: &Array) -> Array {
    x.exp();
}

#[kernel(inline)]
fn nested(x: &Array) -> (Array, (Array, Array)) {
    (x, (x, x))
}

#[kernel(inline)]
fn mismatch(x: &Array) -> (Array, Array) {
    (x, x, x)
}

#[kernel(inline)]
fn single(x: &Array) -> (Array, Array) {
    x
}

#[kernel(inline)]
fn escaped(x: &Array) -> (Array, Array) {
    let storage = scratch::<i32>([]);
    (x, storage)
}

fn main() {}
