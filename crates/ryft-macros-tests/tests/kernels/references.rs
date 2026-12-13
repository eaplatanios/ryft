//! Borrowed reference arguments to ordinary Rust functions called from kernel bodies.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{Add, Array, ArrayType, DataType, InstructionId, ProgramError, ReferenceRoot, TypeError};
use kernels_alias::{KernelError, KernelInitializationError, KernelRead, KernelWrite};

use super::views::update_cache;

/// Copies one tile with the declared padding and clipping. The two indices need not select the same tile.
fn copy_tile<V>(
    source: &impl KernelRead<V>,
    destination: &mut impl KernelWrite<V>,
    write_index: &V,
    read_index: &V,
) -> Result<(), ProgramError> {
    destination.tile_store(std::slice::from_ref(write_index), &source.tile_load(std::slice::from_ref(read_index))?)
}

/// Copies the selected window, filling any padding with zero.
fn copy<V>(source: &impl KernelRead<V>, destination: &mut impl KernelWrite<V>) -> Result<(), ProgramError> {
    destination.store(&source.load_or(0i32)?)
}

/// Reads the selected window without a fill.
fn read<V>(source: &impl KernelRead<V>) -> Result<V, ProgramError> {
    source.load()
}

/// Adds two read-only selections.
fn add<V: Add>(left: &impl KernelRead<V>, right: &impl KernelRead<V>) -> Result<V, ProgramError> {
    left.load()?.add(&right.load()?)
}

/// Returns both snapshots in the order they were taken.
fn update<V>(destination: &mut impl KernelWrite<V>, replacement: &V) -> Result<(V, V), ProgramError> {
    let previous = destination.swap(replacement)?;
    Ok((previous, destination.load()?))
}

#[test]
fn test_kernel_reference_helper_tiles() {
    /// Extracts the two loads and stores from the inline update of the runtime-selected cache row.
    #[kernel(crate = "kernels_alias")]
    fn extracted(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[input(data_type = I32, rank = 1)] values: &Array,
        #[inout(data_type = I32, rank = 2)] cache: &mut Array,
    ) {
        let dst = cache.dynamic_index(0, row.load()).tiles([4]);
        let src = values.tiles([4]).pad(0);
        copy_tile(&src, &mut dst, 0i32, 0i32);
        copy_tile(&src, &mut dst, 1i32, 1i32);
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let vector = ArrayType::new_static(DataType::I32, [6]);
    let matrix = ArrayType::new_static(DataType::I32, [3, 6]);
    let inline = update_cache::definition(&scalar, &vector, &matrix).unwrap();
    let helper = extracted::definition(&scalar, &vector, &matrix).unwrap();
    helper.verify().unwrap();
    assert_eq!(helper.semantic_key().unwrap(), inline.semantic_key().unwrap());
    let values = Array::vector((10i32..16).collect()).unwrap();
    let cache = Array::matrix(3, 6, (0i32..18).collect()).unwrap();
    for index in [-1i32, 1, 7] {
        let row = Array::scalar(index).unwrap();
        assert_eq!(extracted(&row, &values, &cache), update_cache(&row, &values, &cache));
    }
}

#[test]
fn test_kernel_reference_helper_aliases() {
    /// Shared reads may overlap. A write and a read of the same array require provably disjoint views.
    #[kernel(crate = "kernels_alias")]
    fn disjoint(#[inout(data_type = I32, rank = 1)] data: &mut Array) {
        let left = data.slice([0..2]);
        let right = data.slice([2..4]);
        copy(&left, &mut right);
        left.store(add(&right, &data.slice([2..4])));
    }

    /// Two region arguments can denote overlapping parts of the same parameter.
    #[kernel(crate = "kernels_alias")]
    fn overlap(#[inout(data_type = I32, rank = 1)] data: &mut Array) {
        let other = data;
        for i in 0..2 {
            if i == 1 {
                copy(&other.slice([0..2]), &mut data.slice([1..3]));
            }
        }
    }

    /// Distinct local bindings can also alias one scratch allocation.
    #[kernel(crate = "kernels_alias")]
    fn aliases(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let scratch = scratch::<i32>([]);
        let other = scratch;
        for i in 0..1 {
            copy(&scratch, &mut other);
        }
        output.store(1);
    }

    /// The mutable selection depends on a runtime value and may overlap the static selection.
    #[kernel(crate = "kernels_alias")]
    fn uncertain(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[inout(data_type = I32, rank = 1)] data: &mut Array,
    ) {
        copy(&data.index(0, 0), &mut data.dynamic_index(0, row.load()));
    }

    let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    assert_eq!(disjoint(&input), Ok(Array::vector(vec![2i32, 4, 1, 2]).unwrap()));
    let vector = ArrayType::new_static(DataType::I32, [4]);
    let error = KernelError::Program(ProgramError::Type(TypeError::invalid(
        "kernel helper references must be statically disjoint when either is mutable",
    )));
    assert_eq!(overlap::definition(&vector).map(|_| ()), Err(error.clone()));
    assert_eq!(aliases::definition().map(|_| ()), Err(error.clone()));
    assert_eq!(uncertain::definition(&ArrayType::scalar(DataType::I32), &vector).map(|_| ()), Err(error));
}

#[test]
fn test_kernel_reference_helper_scratch() {
    /// Updates scratch inside nested regions and combines the old and new values.
    #[kernel(crate = "kernels_alias")]
    fn nested(#[input(data_type = I32, rank = 0)] x: &Array, #[output(data_type = I32, shape = [])] y: &mut Array) {
        let data = scratch::<i32>([]);
        copy(&x, &mut data);
        let mut result = 0;
        for i in 0..2 {
            if i == 1 {
                let (old, new) = update(&mut data, 7);
                result = old + new;
            }
        }
        y.store(result + read(&data));
    }

    /// Rebinding the same name allocates fresh storage. The saved reference keeps its original allocation.
    #[kernel(crate = "kernels_alias")]
    fn rebound(#[output(data_type = I32, shape = [])] y: &mut Array) {
        let mut current = scratch::<i32>([]);
        current.store(3);
        let previous = current;
        current = scratch_aligned::<i32>([], 4);
        copy(&previous, &mut current);
        previous.store(7);
        y.store(read(&current));
    }

    assert_eq!(rebound::<Array>(), Ok(Array::scalar(3i32).unwrap()));
    assert_eq!(nested(&Array::scalar(3i32).unwrap()), Ok(Array::scalar(17i32).unwrap()));
}

#[test]
fn test_kernel_reference_helper_masked_window() {
    /// Copies a partially populated last block, leaving the clipped elements untouched.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn masked(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
    ) {
        copy(&x, &mut y);
    }

    /// The helper has no permission to perform a raw read of the padding.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn unmasked(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
    ) {
        y.store(read(&x));
    }

    let input = Array::vector(vec![10i32, 20, 30]).unwrap();
    assert_eq!(masked(&input), Ok(input));
    let error = TypeError::invalid("kernel helper cannot read a masked window without a fill");
    assert_eq!(
        unmasked::definition(&ArrayType::new_static(DataType::I32, [3])).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );
}

#[test]
fn test_kernel_reference_helper_initialization() {
    /// A helper must initialize scratch before reading it.
    #[kernel(crate = "kernels_alias")]
    fn uninitialized(#[output(data_type = I32, shape = [])] y: &mut Array) {
        let data = scratch::<i32>([]);
        y.store(read(&data));
    }

    /// Reading a destination in a helper still conflicts with a pending asynchronous copy.
    #[kernel(crate = "kernels_alias")]
    fn pending(#[input(data_type = I32, rank = 1)] x: &Array, #[output(data_type = I32, shape = [4])] y: &mut Array) {
        let data = scratch_aligned::<i32>([4], 16);
        let token = x.copy_to(data);
        y.store(read(&data));
        token.wait();
    }

    let definition = uninitialized::definition().unwrap();
    let region = definition.body().entry_region_ref().id();
    assert_eq!(
        definition.verify().map(|_| ()),
        Err(KernelInitializationError::UninitializedRead {
            instruction: InstructionId::new(region, 1),
            root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
        }),
    );
    let definition = pending::definition(&ArrayType::new_static(DataType::I32, [4])).unwrap();
    let region = definition.body().entry_region_ref().id();
    assert_eq!(
        definition.verify().map(|_| ()),
        Err(KernelInitializationError::PendingCopyAccess {
            instruction: InstructionId::new(region, 2),
            token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
        }),
    );
}
