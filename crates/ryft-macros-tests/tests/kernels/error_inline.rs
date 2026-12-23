use ryft_macros::kernel;

#[kernel(inline, grid(i = 1), requires = true)]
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

#[kernel(inline, crate = "ryft_kernels", extension = ryft_kernels::NoKernelExtension)]
fn portable_only(x: &Array) -> Array {
    x
}

#[kernel(inline, crate = "ryft_kernels")]
fn incompatible(x: &Array) -> Array {
    portable_only(x)
}

#[kernel(inline, extension = ryft_kernels::NoKernelExtension)]
fn token(x: &Array) -> Array {
    let from = scratch::<i32>([]);
    let to = scratch::<i32>([]);
    from.store(x);
    from.copy_to(to)
}

#[kernel(inline, inline_helpers(scale, extension(r#scale)))]
fn conflicting(x: &Array) -> Array {
    x
}

#[kernel(inline, inline_helpers(scale), inline_helpers(shift))]
fn duplicate_list(x: &Array) -> Array {
    x
}

#[kernel(inline, inline_helpers(math::__kernel_scale))]
fn reserved_path(x: &Array) -> Array {
    x
}

#[kernel(inline, crate = "ryft_kernels")]
fn scale<T: ryft_core::ArrayElement, const WIDTH: usize>(x: &Array) -> Array {
    x * scalar::<T>(WIDTH)
}

#[kernel(inline, crate = "ryft_kernels", inline_helpers(scale))]
fn missing_size(x: &Array) -> Array {
    scale::<f32>(x)
}

#[kernel(inline, crate = "ryft_kernels", inline_helpers(scale))]
fn extra_argument(x: &Array) -> Array {
    scale::<f32, 4, _>(x)
}

#[kernel(inline)]
fn dimension(position: &Dimension) -> Array {
    position
}

fn main() {}
