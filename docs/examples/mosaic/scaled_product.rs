// ANCHOR: imports
use ryft::mosaic::kernels::gpu::{
    GpuOperation, nvfp4_quantize, tmem_scaled_matmul,
};
use ryft::{Nvfp4GlobalScaling, Nvfp4ScaleSelection, kernel};
// ANCHOR_END: imports

// ANCHOR: kernel
#[kernel(extension = GpuOperation)]
fn scaled_product(
    #[input(data_type = BF16, rank = 2)] input: &Array,
    #[input(data_type = BF16, rank = 2)] weights: &Array,
    #[output(data_type = F32, shape = [input.shape()[0], weights.shape()[0]])]
    output: &mut Array,
) {
    let (left, left_scales, tokens) = nvfp4_quantize(
        input.load(),
        Nvfp4GlobalScaling::PerSlice,
        Nvfp4ScaleSelection::FourOverSix,
    );
    let (right, right_scales, expert) = nvfp4_quantize(
        weights.load(),
        Nvfp4GlobalScaling::PerGroup,
        Nvfp4ScaleSelection::Six,
    );
    let product = tmem_scaled_matmul(left, right, left_scales, right_scales);
    output.store(product * tokens * expert);
}
// ANCHOR_END: kernel
