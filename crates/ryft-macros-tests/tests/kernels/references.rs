//! Borrowed reference arguments to ordinary Rust functions called from kernel bodies.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{
    Add, Array, ArrayType, DataType, InstructionId, ProgramError, ReferenceRoot, ReferenceWrite, Sub, TypeError,
};
use kernels_alias::{
    KernelContextExtension, KernelDefinition, KernelError, KernelInitializationError, KernelRead,
    KernelReferenceTarget, KernelWrite, TileRead, TileWrite,
};

use super::views::update_cache;

/// Copies one tile with the declared padding and clipping. The two indices need not select the same tile.
fn copy_tile<V, I>(
    source: &impl TileRead<V, I>,
    destination: &mut impl TileWrite<V, I>,
    write_index: &I,
    read_index: &I,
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

/// Returns which elements are valid in a selected parameter window, without accessing their contents.
fn validity<V>(source: &impl KernelRead<V>) -> Result<V, ProgramError> {
    source.window_mask()
}

/// Adds two read-only selections.
fn add<V: Add>(left: &impl KernelRead<V>, right: &impl KernelRead<V>) -> Result<V, ProgramError> {
    left.load()?.add(&right.load()?)
}

/// Subtracts the second selection from the first and adds the offset.
fn combine<V: Add + Sub>(
    values: [&impl KernelRead<V>; 2],
    offsets: [&impl KernelRead<V>; 1],
    output: &mut impl KernelWrite<V>,
) -> Result<(), ProgramError> {
    let difference = values[0].load()?.sub(&values[1].load()?)?;
    output.store(&difference.add(&offsets[0].load()?)?)
}

/// Returns both snapshots in the order they were taken.
fn update<V>(destination: &mut impl KernelWrite<V>, replacement: &V) -> Result<(V, V), ProgramError> {
    let previous = destination.swap(replacement)?;
    Ok((previous, destination.load()?))
}

#[test]
fn test_kernel_reference_helper_tiles() {
    /// Binds the tile indices to locals so they stage as scalar arrays.
    #[kernel(crate = "kernels_alias")]
    fn inline(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[input(data_type = I32, rank = 1)] values: &Array,
        #[inout(data_type = I32, rank = 2)] cache: &mut Array,
    ) {
        let dst = cache.dynamic_index(0, row.load()).tiles([4]);
        let src = values.tiles([4]).pad(0);
        let first_write = 0i32;
        let first_read = 0i32;
        dst.store([first_write], src.load([first_read]));
        let second_write = 1i32;
        let second_read = 1i32;
        dst.store([second_write], src.load([second_read]));
    }

    /// Copies the same tiles with either dimension or scalar array indices.
    #[kernel(crate = "kernels_alias")]
    fn extracted<const DIMENSIONS: usize>(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[input(data_type = I32, rank = 1)] values: &Array,
        #[inout(data_type = I32, rank = 2)] cache: &mut Array,
    ) {
        let dst = cache.dynamic_index(0, row.load()).tiles([4]);
        let src = values.tiles([4]).pad(0);

        #[specialize]
        if DIMENSIONS == 1 {
            #[unroll]
            for i in 0..2 {
                let write: Dimension = i;
                let read: Dimension = i;
                copy_tile(&src, &mut dst, write, read);
            }
        } else {
            copy_tile(&src, &mut dst, 0i32, 0i32);
            copy_tile(&src, &mut dst, 1i32, 1i32);
        }
    }

    let scalar = ArrayType::scalar(DataType::I32);
    let vector = ArrayType::new_static(DataType::I32, [6]);
    let matrix = ArrayType::new_static(DataType::I32, [3, 6]);
    let inline = inline::definition(&scalar, &vector, &matrix).unwrap();
    let direct = update_cache::definition(&scalar, &vector, &matrix).unwrap();
    let arrays = extracted::definition::<0>(&scalar, &vector, &matrix).unwrap();
    let dimensions = extracted::definition::<1>(&scalar, &vector, &matrix).unwrap();
    for (helper, expected) in [(&arrays, inline), (&dimensions, direct)] {
        helper.verify().unwrap();
        assert_eq!(helper.semantic_key().unwrap(), expected.semantic_key().unwrap());
    }

    let values = Array::vector((10i32..16).collect()).unwrap();
    let cache = Array::matrix(3, 6, (0i32..18).collect()).unwrap();
    for index in [-1i32, 1, 7] {
        let row = Array::scalar(index).unwrap();
        let expected = update_cache(&row, &values, &cache);
        assert_eq!(extracted::<0, _>(&row, &values, &cache), expected);
        assert_eq!(extracted::<1, _>(&row, &values, &cache), expected);
    }
}

#[test]
fn test_kernel_reference_helper_arrays() {
    /// The swaps select successive elements before the second array reads the updated position.
    #[kernel(crate = "kernels_alias")]
    fn selected(
        #[input(data_type = I32, rank = 1)] data: &Array,
        #[inout(data_type = I32, rank = 0)] position: &mut Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        combine(
            [&data.dynamic_index(0, position.swap(1)), &data.dynamic_index(0, position.swap(2))],
            [&data.dynamic_index(0, position.load())],
            &mut output,
        );
    }

    /// Only the second element of the first array overlaps the destination.
    #[kernel(crate = "kernels_alias")]
    fn overlap(#[inout(data_type = I32, rank = 1)] data: &mut Array) {
        let first = data.index(0, 0);
        combine([&first, &data.index(0, 1)], [&first], &mut data.index(0, 1));
    }

    let data = Array::vector(vec![3i32, 5, 11]).unwrap();
    let position = Array::scalar(0i32).unwrap();
    assert_eq!(selected(&data, &position), Ok((Array::scalar(2i32).unwrap(), Array::scalar(9i32).unwrap())));

    let error = TypeError::invalid("kernel helper references must be statically disjoint when either is mutable");
    let vector = ArrayType::new_static(DataType::I32, [3]);
    assert_eq!(overlap::definition(&vector).map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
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

    /// The first selection keeps its original read-only root. The second inherits the new root's write access.
    #[kernel(crate = "kernels_alias")]
    fn rebound(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[inout(data_type = I32, rank = 1)] state: &mut Array,
    ) {
        let mut root = input;
        let source = root.slice([0..2]);
        root = state;
        let destination = root.slice([2..4]);
        copy(&source, &mut destination);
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
    let state = Array::vector(vec![9i32, 8, 7, 6]).unwrap();
    assert_eq!(rebound(&input, &state), Ok(Array::vector(vec![9i32, 8, 1, 2]).unwrap()));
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
fn test_kernel_reference_helper_window_mask() {
    /// The first element of the second window may be entirely beyond the input.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn direct(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
        #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] output: &mut Array,
    ) {
        output.store(input.slice([0..1]).window_mask());
    }

    /// The helper sees the same selection and window policy as the direct access.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn extracted(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
        #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] output: &mut Array,
    ) {
        let first = input.slice([0..1]);
        output.store(validity(&first));
    }

    for (extent, expected) in [(2, [true, false]), (3, [true, true])] {
        let input = Array::vector(vec![1i32; extent]).unwrap();
        let expected = Array::vector(expected.to_vec()).unwrap();
        let argument = ArrayType::new_static(DataType::I32, [extent]);
        let inline = direct::definition(&argument).unwrap();
        let helper = extracted::definition(&argument).unwrap();
        let explicit: KernelDefinition = KernelDefinition::trace(inline.operation().clone(), |(references, _)| {
            let first = references[0].slice_ranges(&[Some(0..1)])?;
            references[1].write(&references[0].context().window_mask(&first)?)
        })
        .unwrap();
        for definition in [&inline, &helper] {
            assert_eq!(definition.semantic_key().unwrap(), explicit.semantic_key().unwrap());
            assert_eq!(definition.body().to_string(), explicit.body().to_string());
            assert_eq!(definition.references(), explicit.references());
            assert_eq!(definition.effects(), explicit.effects());
        }
        assert_eq!(direct(&input), Ok(expected.clone()));
        assert_eq!(extracted(&input), Ok(expected.clone()));
        assert_eq!(explicit.interpret(vec![input], 2), Ok(vec![expected]));
    }
}

#[test]
fn test_kernel_reference_helper_selected_window_mask() {
    /// A row index captured before rebinding selects either the valid row or the padded one in the last block.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn selected(
        #[input(data_type = I32, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] direct: &mut Array,
        #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] helper: &mut Array,
    ) {
        let mut position = row.load();
        let line = input.slice([.., 1..3]).dynamic_index(0, position);
        position = 0i32;
        direct.index(0, 0).store(line.index(0, 0).window_mask());
        helper.index(0, 0).store(validity(&line.dynamic_index(0, position)));
    }

    let matrix = Array::matrix(3, 3, (1i32..=9).collect()).unwrap();
    for (row, mask) in [(0i32, [true, true]), (1, [true, false]), (-1, [true, false])] {
        let expected = Array::vector(mask.to_vec()).unwrap();
        assert_eq!(selected(&matrix, &Array::scalar(row).unwrap()), Ok((expected.clone(), expected)));
    }
}

#[test]
fn test_kernel_reference_helper_copy_reservations() {
    /// Querying the validity of a pending destination does not read its contents. The wait makes its data readable.
    #[kernel(crate = "kernels_alias")]
    fn after_wait(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = Boolean, shape = [2])] mask: &mut Array,
        #[output(data_type = I32, shape = [2])] result: &mut Array,
    ) {
        let staging = scratch::<i32>([4]);
        let dst = staging.slice([1..3]);
        let token = input.copy_to(dst);
        mask.store(dst.window_mask());
        token.wait();
        result.store(read(&dst));
    }

    /// Reading the selected destination from a helper before the wait would observe incomplete data.
    #[kernel(crate = "kernels_alias")]
    fn before_wait(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [2])] result: &mut Array,
    ) {
        let staging = scratch::<i32>([4]);
        let dst = staging.slice([1..3]);
        let token = input.copy_to(dst);
        result.store(read(&dst));
        token.wait();
    }

    let input = Array::vector(vec![1i32, 2]).unwrap();
    assert_eq!(after_wait(&input), Ok((Array::vector(vec![true, true]).unwrap(), input)));
    let definition = before_wait::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
    let region = definition.body().entry_region_ref().id();
    assert_eq!(
        definition.validate_for_staging(),
        Err(KernelInitializationError::PendingCopyAccess {
            instruction: InstructionId::new(region, 2),
            token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
        }),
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
