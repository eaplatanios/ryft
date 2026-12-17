//! Matrix kernels, schedules and scalar references shared by the benchmark and the cross-adapter tests.

use std::num::NonZeroUsize;

use ryft::kernels::{KernelDefinition, KernelSchedule};
use ryft::{Array, ArrayType, DataType, Typed, bf16, kernel};

/// One schedule of the same product. Labels and resource reports use the kernel's const parameters.
pub(super) struct Variant {
    pub(super) name: &'static str,
    pub(super) definition: KernelDefinition,
    pub(super) window: usize,
    pub(super) stages: usize,
    pub(super) schedule: KernelSchedule,
}

impl Variant {
    /// Unroll a complete window and use a sequential grid dimension for any remaining windows.
    fn finite<const WINDOW: usize, const STAGES: usize>(
        name: &'static str,
        left: &ArrayType,
        right: &ArrayType,
        schedule: KernelSchedule,
    ) -> Self {
        let definition = product::definition::<WINDOW, STAGES>(left, right).unwrap();
        Self { name, definition, window: WINDOW, stages: STAGES, schedule }
    }

    /// Keep the accumulator in a loop, including any short last window.
    fn compact<const TILES: usize, const WINDOW: usize, const STAGES: usize>(
        name: &'static str,
        left: &ArrayType,
        right: &ArrayType,
        schedule: KernelSchedule,
    ) -> Self {
        let definition = compact::definition::<TILES, WINDOW, STAGES>(left, right).unwrap();
        Self { name, definition, window: WINDOW, stages: STAGES, schedule }
    }
}

/// Reduces a sequence of 8 by 16 and 16 by 16 blocks. A full-length window unrolls the entire product. A shorter window
/// drains the copies before the next step uses the same storage for different tiles.
#[kernel(
    grid(batch = left.shape()[0], step = sequential(left.shape()[1].div_ceil(WINDOW))),
    requires = left.shape()[1] == right.shape()[1] && left.shape()[1] % WINDOW == 0,
)]
fn product<const WINDOW: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 4, block = [1, WINDOW, 8, 16], index = [batch, step, 0, 0])] left: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, WINDOW, 16, 16], index = [batch, step, 0, 0])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], 8, 16], block = [1, 8, 16], index = [batch, 0, 0])]
    output: &mut Array,
) {
    if step == 0 {
        output.store(zeros::<f32>([1, 8, 16]));
    }
    let mut total = output.index(0, 0).load();
    #[specialize]
    if STAGES == 0 {
        #[unroll]
        for i in 0..WINDOW {
            let a = left.index(0, 0).index(0, i).load();
            total += a.dot::<f32>(right.index(0, 0).index(0, i).load());
        }
    } else {
        #[pipeline(WINDOW, stages = STAGES)]
        for (i, a) in left.index(0, 0) {
            total += a.dot::<f32>(right.index(0, 0).index(0, i).load());
        }
    }
    output.index(0, 0).store(total);
}

/// Keep the accumulator inside the loop. Unlike the grid version, the body can use the absolute contracting tile index
/// and a final window can contain fewer than `WINDOW` complete tiles.
#[kernel(grid(batch = left.shape()[0]), requires = left.shape()[1] == right.shape()[1])]
pub(super) fn compact<const TILES: usize, const WINDOW: usize, const STAGES: usize>(
    #[input(data_type = BF16, rank = 4, block = [1, TILES, 8, 16], index = [batch, 0, 0, 0])] left: &Array,
    #[input(data_type = BF16, rank = 4, block = [1, TILES, 16, 16], index = [batch, 0, 0, 0])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], 8, 16], block = [1, 8, 16], index = [batch, 0, 0])]
    output: &mut Array,
) {
    let mut total = zeros::<f32>([8, 16]);
    #[specialize]
    if STAGES == 0 {
        for i in 0..TILES {
            let a = left.index(0, 0).dynamic_index(0, i).load();
            total += a.dot::<f32>(right.index(0, 0).dynamic_index(0, i).load());
        }
    } else {
        #[pipeline(TILES, window = WINDOW, stages = STAGES)]
        for (i, a) in left.index(0, 0) {
            total += a.dot::<f32>(right.index(0, 0).dynamic_index(0, i).load());
        }
    }
    output.index(0, 0).store(total);
}

/// Small signed integers keep every partial product and sum exact in `F32`. The second sample changes both operands and
/// pads the last five contracting positions with zeroes in the left matrix only.
pub(super) fn sample(batches: usize, tiles: usize, tail: bool) -> (Vec<Array>, Array) {
    let seed = usize::from(tail);
    let mut left = Vec::with_capacity(batches * tiles * 128);
    let mut right = Vec::with_capacity(batches * tiles * 256);
    let mut expected = vec![0.0f32; batches * 128];

    for batch in 0..batches {
        for tile in 0..tiles {
            for i in 0..128 {
                let value = if tail && tile + 1 == tiles && i % 16 >= 11 {
                    0.0
                } else {
                    ((batch * 7 + tile * 13 + i * 3 + seed) % 31) as f32 - 15.0
                };
                left.push(bf16::from_f32(value));
            }

            for i in 0..256 {
                let value = ((batch * 5 + tile * 11 + i * 7 + seed) % 37) as f32 - 18.0;
                right.push(bf16::from_f32(value));
            }

            let index = batch * tiles + tile;
            for row in 0..8 {
                for k in 0..16 {
                    let a = f32::from(left[index * 128 + row * 16 + k]);
                    for column in 0..16 {
                        let b = f32::from(right[index * 256 + k * 16 + column]);
                        expected[batch * 128 + row * 16 + column] += a * b;
                    }
                }
            }
        }
    }

    let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [batches, tiles, 8, 16]), &left).unwrap();
    let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [batches, tiles, 16, 16]), &right).unwrap();
    let output = Array::from_elements(ArrayType::new_static(DataType::F32, [batches, 8, 16]), &expected).unwrap();
    (vec![left, right], output)
}

/// Both drained and partially drained cases use identical kernels and differ only in requested buffering depth.
pub(super) fn variants<const TILES: usize>(inputs: &[Array]) -> Vec<Variant> {
    let [left, right] = inputs else { unreachable!() };
    let (left, right) = (&left.r#type(), &right.r#type());
    let serial = KernelSchedule::default();
    let partial = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
    let triple = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
    let mut variants = vec![
        Variant::finite::<TILES, 0>("direct", left, right, serial),
        Variant::finite::<TILES, 1>("single", left, right, serial),
        Variant::finite::<TILES, 2>("drained", left, right, serial),
        Variant::finite::<TILES, 2>("partial", left, right, partial),
    ];

    if TILES > 4 && TILES.is_multiple_of(4) {
        variants.push(Variant::finite::<4, 2>("window", left, right, partial));
    }

    if TILES > 2 && TILES.is_multiple_of(2) {
        variants.push(Variant::finite::<2, 2>("window_pair", left, right, partial));
    }

    variants.extend([
        Variant::compact::<TILES, 1, 0>("loop_direct", left, right, serial),
        Variant::compact::<TILES, 1, 1>("loop_unit", left, right, serial),
        Variant::compact::<TILES, 2, 1>("loop_single", left, right, serial),
        Variant::compact::<TILES, 4, 2>("loop_drained", left, right, serial),
        Variant::compact::<TILES, 4, 2>("loop", left, right, partial),
        Variant::compact::<TILES, 2, 2>("loop_pair_drained", left, right, serial),
        Variant::compact::<TILES, 2, 2>("loop_pair", left, right, partial),
        Variant::compact::<TILES, 4, 3>("loop_three", left, right, triple),
    ]);

    variants
}
