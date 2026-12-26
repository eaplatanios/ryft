//! Explicit cuTile alternatives for KV append and routed expert projections in the Inkling 2 decode experiment.
//!
//! Each program in [`append`] owns one row and KV head in both caches. The model supplies the post-convolution,
//! rounded vectors and the active mask. [`DirectExpertProjector`] reads selected rows of the resident expert
//! matrices in the contraction. The host selects each alternative independently before compilation. The ordinary
//! model remains available for other layouts, numerical modes and transformations.

use std::error::Error;
use std::path::PathBuf;

use ryft_core::{ProgramError, Typed};
use ryft_cuda::kernels::cutile::{Compiler, Options, Target};
use ryft_cuda::xla::{CuTileCustomCallAdapter, DeviceExtension};
use ryft_kernels::{KernelCallContext, KernelSchedule};
use ryft_macros::kernel;
use ryft_xla::{ArrayCompilationTracer, KernelCompilerBinding};

#[cfg(test)]
mod benchmark;
mod experts;

pub use experts::DirectExpertProjector;

/// Updates a single token in each active row. Ignore out-of-range positions before forming either store.
#[kernel(
    crate = "ryft_kernels",
    grid(row = keys.shape()[0], head = keys.shape()[2]),
    requires = keys.shape()[1] > 0 && keys.shape()[1] <= MAX_LENGTH
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == keys.shape()[3]
        && key.shape()[0] == keys.shape()[0] && key.shape()[1] == 1
        && key.shape()[2] == keys.shape()[2] && key.shape()[3] == keys.shape()[3]
        && value.shape()[0] == keys.shape()[0] && value.shape()[1] == 1
        && value.shape()[2] == keys.shape()[2] && value.shape()[3] == keys.shape()[3]
        && lengths.shape()[0] == keys.shape()[0] && lengths.shape()[1] == 1
        && active.shape()[0] == keys.shape()[0] && active.shape()[1] == 1,
)]
fn update(
    #[inout(data_type = BF16, rank = 4, block = [1, keys.shape()[1], 1, keys.shape()[3]], index = [row, 0, head, 0])]
    keys: &mut Array,
    #[inout(data_type = BF16, rank = 4, block = [1, keys.shape()[1], 1, keys.shape()[3]], index = [row, 0, head, 0])]
    values: &mut Array,
    #[input(data_type = BF16, rank = 4, block = [1, 1, 1, keys.shape()[3]], index = [row, 0, head, 0])] key: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, 1, 1, keys.shape()[3]], index = [row, 0, head, 0])] value: &Array,
    #[input(data_type = I32, rank = 2, block = [1, 1], index = [row, 0])] lengths: &Array,
    #[input(data_type = Boolean, rank = 2, block = [1, 1], index = [row, 0])] active: &Array,
) {
    let position = lengths.load().reshape([]);
    if active.load().reshape([]) & (position >= 0i32) & (position < scalar::<i32>(keys.shape()[1])) {
        keys.dynamic_index(1, position).store(key.load().reshape([1, 1, keys.shape()[3]]));
        values.dynamic_index(1, position).store(value.load().reshape([1, 1, keys.shape()[3]]));
    }
}

/// The position arrays use signed 32-bit offsets.
const MAX_LENGTH: usize = i32::MAX as usize;

/// Stages one append into the decoder. Both caches have shape `[batch, capacity, heads, width]`, and the new
/// key and value each have a single token in the second axis. Lengths and active flags have shape `[batch, 1]`.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an invalid shape or type, or if verification or staging fails.
pub fn append(
    keys: &ArrayCompilationTracer,
    values: &ArrayCompilationTracer,
    key: &ArrayCompilationTracer,
    value: &ArrayCompilationTracer,
    lengths: &ArrayCompilationTracer,
    active: &ArrayCompilationTracer,
) -> Result<(ArrayCompilationTracer, ArrayCompilationTracer), ProgramError> {
    let inputs = [keys, values, key, value, lengths, active];
    let definition = update::definition(
        &keys.r#type(),
        &values.r#type(),
        &key.r#type(),
        &value.r#type(),
        &lengths.r#type(),
        &active.r#type(),
    )
    .map_err(ProgramError::custom)?;
    let outputs = keys.value().context().call_projected_kernel(&definition, &inputs.map(Clone::clone))?;
    let [keys, values] = <[_; 2]>::try_from(outputs)
        .map_err(|_| ProgramError::MalformedProgram("expected two cache outputs".to_owned()))?;
    Ok((keys, values))
}

/// Returns the cuTile target of the first addressable CUDA device. Pass it to [`DirectExpertProjector::new`], so the
/// projection kernels follow the device that the [compiler binding](binding) targets.
///
/// # Errors
///
/// Returns an error if the client has no addressable device or the device reports no supported compute capability.
pub fn target(client: &ryft_pjrt::Client<'_>) -> Result<Target, Box<dyn Error>> {
    let device = client.addressable_devices()?.into_iter().next().ok_or("no addressable device")?;
    let capability = device.cuda_compute_capability()?;
    Ok(Target::new(capability.major(), capability.minor())?)
}

/// Targets the first addressable CUDA device using the assembler selected by `RYFT_CUTILE_TILEIRAS`.
///
/// # Errors
///
/// Returns an error if the device, compute capability or configured assembler is unavailable or invalid.
pub fn binding(client: &ryft_pjrt::Client<'_>) -> Result<KernelCompilerBinding, Box<dyn Error>> {
    let target = target(client)?;
    let path = PathBuf::from(std::env::var_os("RYFT_CUTILE_TILEIRAS").ok_or("missing RYFT_CUTILE_TILEIRAS")?);
    Ok(KernelCompilerBinding::new(
        Compiler::new(path),
        target,
        Options::default(),
        KernelSchedule::default(),
        CuTileCustomCallAdapter,
        10_000,
    )?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, DataType};

    use super::update;

    #[test]
    fn test_update() {
        let cache = ArrayType::new_static(DataType::BF16, [5, 4, 2, 8]);
        let token = ArrayType::new_static(DataType::BF16, [5, 1, 2, 8]);
        let lengths = ArrayType::new_static(DataType::I32, [5, 1]);
        let active = ArrayType::new_static(DataType::Boolean, [5, 1]);
        let definition = update::definition(&cache, &cache, &token, &token, &lengths, &active).unwrap();
        let mut keys = 0x7f80u16.to_ne_bytes().repeat(5 * 4 * 16);
        let mut values = 0x7fc1u16.to_ne_bytes().repeat(5 * 4 * 16);
        let key = (0..80).flat_map(|i| (0x4000u16 + i).to_ne_bytes()).collect::<Vec<_>>();
        let value = (0..80).flat_map(|i| (0xc000u16 + i).to_ne_bytes()).collect::<Vec<_>>();
        let inputs = vec![
            Array::from_logical_bytes(cache.clone(), &keys).unwrap(),
            Array::from_logical_bytes(cache, &values).unwrap(),
            Array::from_logical_bytes(token.clone(), &key).unwrap(),
            Array::from_logical_bytes(token, &value).unwrap(),
            Array::from_elements(lengths, &[0i32, 3, 1, -1, 4]).unwrap(),
            Array::from_elements(active, &[true, true, false, true, true]).unwrap(),
        ];
        let outputs = definition.interpret(inputs, 1024).unwrap();
        for (row, position) in [(0, 0), (1, 3)] {
            let start = 32 * (4 * row + position);
            let offset = 32 * row;
            keys[start..start + 32].copy_from_slice(&key[offset..offset + 32]);
            values[start..start + 32].copy_from_slice(&value[offset..offset + 32]);
        }
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].logical_bytes(), keys);
        assert_eq!(outputs[1].logical_bytes(), values);
    }

    #[test]
    fn test_update_invalid_shapes() {
        let cache = ArrayType::new_static(DataType::BF16, [2, 16, 8, 128]);
        let token = ArrayType::new_static(DataType::BF16, [2, 1, 8, 128]);
        let lengths = ArrayType::new_static(DataType::I32, [2, 1]);
        let active = ArrayType::new_static(DataType::Boolean, [2, 1]);
        assert!(update::definition(&cache, &token, &token, &token, &lengths, &active).is_err());
        assert!(update::definition(&cache, &cache, &cache, &token, &lengths, &active).is_err());
        assert!(update::definition(&cache, &cache, &token, &token, &lengths, &lengths).is_err());
    }
}
