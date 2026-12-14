use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels", extension = ryft_kernels::NoKernelExtension)]
fn typed(#[output(data_type = I32, shape = [])] output: &mut Array) {
    output.store(0);
}

fn main() {
    let _ = typed::definition();
    let _ = typed::<ryft_core::Array>();
}
