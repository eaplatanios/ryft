//! Packs the inputs of two requests into one transfer with the batch binder that the `ryft-macros` README describes.
//! The kernel reads `samples` and `offsets`, which travel together in one byte packet. The example groups two
//! requests in one slot, recovers both from the packet in one statement and runs each request in the host interpreter.
//! A staged program makes the same calls with tracers.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_packed_inputs
//! ```

use std::error::Error;

use ryft::kernels::KernelInputBuffers;
use ryft::{Array, Typed, kernel};

/// Adds an offset to the square of each sample.
#[kernel(batch(samples, offsets))]
fn shifted_squares(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[input(data_type = F32, rank = 1)] offsets: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]])] shifted: &mut Array,
) {
    let values = samples.load();
    shifted.store(values * values + offsets.load());
}

fn main() -> Result<(), Box<dyn Error>> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0])?;
    let later = Array::vector(vec![0.5f32, 2.0, -1.0])?;
    let offsets = Array::vector(vec![1.0f32, 1.0, 1.0])?;
    let (definition, binder) = shifted_squares::specialize(&samples.r#type(), &offsets.r#type())?;

    // Pack both requests densely into one slot. Each request holds six `F32` values, so the packet has 48 bytes.
    // The returned bytes share the slot with `buffers` until every handle to them is dropped.
    let group = binder.group::<2>(1)?;
    let mut buffers = KernelInputBuffers::new(group.batch(), 1)?;
    let first = binder.prepare_inputs(&samples, &offsets)?;
    let second = binder.prepare_inputs(&later, &offsets)?;
    let bytes = group.try_pack(&mut buffers, &[first, second])?.ok_or("every slot is busy")?;
    assert_eq!(bytes.len(), 48);

    // Recover both requests and run each one with the reference interpreter.
    let packed = Array::new(group.batch().packed_type().clone(), bytes.to_vec())?;
    let [(samples_a, offsets_a), (samples_b, offsets_b)] = binder.unpack_group(&group, &packed)?;
    let (inputs, finish) = binder.bind(&samples_a, &offsets_a)?;
    let shifted_a = finish(definition.interpret(vec![inputs.0, inputs.1], 1)?)?;
    let (inputs, finish) = binder.bind(&samples_b, &offsets_b)?;
    let shifted_b = finish(definition.interpret(vec![inputs.0, inputs.1], 1)?)?;
    assert_eq!(shifted_a.elements::<f32>()?, vec![5.0, 2.0, 10.0]);
    assert_eq!(shifted_b.elements::<f32>()?, vec![1.25, 5.0, 2.0]);
    println!("{:?}", shifted_a.elements::<f32>()?);
    println!("{:?}", shifted_b.elements::<f32>()?);

    Ok(())
}
