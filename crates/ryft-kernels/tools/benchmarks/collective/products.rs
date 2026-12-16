//! Three-stage PTX implementation of independently rounded `BF16` panel products on Blackwell.
//!
//! Match the entire portable definition, including the grid, mappings, initial value, loop, precision and final store.
//! Checking for a dot inside a loop would also match programs that add bias or accumulate into the previous dot. A
//! paired launch either has an unused peer binding or reads a dense gathered matrix. In the latter case, each launch
//! processes a single shard using an offset into the full logical grid.
//!
//! Each block has one copy warp, one matrix warp and four warps adding the products in order. The three slots hold
//! distinct pairs of shared-memory tiles and distinct tensor-memory outputs. The copy warp waits for the old multiply,
//! while the matrix warp waits for the new inputs and all four readers of the old product. This permits loading,
//! multiplying and adding three different iterations concurrently.
//!
//! Persistent workers visit a cyclic subset of a single shard. The three warps' roles share one continuous sequence of
//! steps across tiles. Only the copy warp and the readers need tile coordinates. An output boundary resets the sum and
//! the contraction index, never the slot number or barrier phase.

use std::fmt::Write;
use std::num::NonZeroUsize;

use ryft_core::{ArrayType, DataType, Typed};
use ryft_cuda::kernels::cutile::{PtxKernel, PtxTensorMap};
use ryft_cuda::{CudaArtifactFormat, CudaKernelArtifact, CudaKernelLaunchDimensions};
use ryft_kernels::{KernelSchedule, PeerKernel, VerifiedKernel};
use ryft_macros::kernel;

/// Six warps, with the first four owning the rows of the output tile.
pub(super) const BLOCK: [u32; 3] = [192, 1, 1];

/// Three pairs of `BF16` tiles, nine barriers and an eight-byte slot for the tensor-memory address.
pub(super) const SHARED_MEMORY_BYTES: u32 = 3 * 2 * 128 * 128 * 2 + 10 * 8;

/// Portable specification for the matching program, with or without an additional peer parameter.
macro_rules! product {
    ($name:ident, $($peer:tt)*) => {
        // Only the definition is used to match the kernel. A portable kernel also generates a callable.
        #[allow(dead_code)]
        #[kernel(crate = "ryft_kernels", grid(row = grouped(left.shape()[0], 2), column = right.shape()[0]))]
        pub(super) fn $name(
            #[input(data_type = BF16, rank = 3)] left: &Array,
            #[input(data_type = BF16, rank = 3)] right: &Array,
            $($peer)*
            #[output(
                data_type = F32, shape = [left.shape()[0] * 128, right.shape()[0] * 128],
                block = [128, 128], index = [row, column],
            )]
            product: &mut Array,
        ) {
            let a = left.tiles([1, 1, 16384]).pad(0.0);
            let b = right.tiles([1, 1, 16384]).pad(0.0);
            let mut total = zeros::<f32>([128, 128]);
            for step in 0..left.shape()[1] {
                // Keep the expected permutations independent of the helper that authors call.
                let lhs = a.load([row, step, 0]);
                let rhs = b.load([column, step, 0]);
                let rows = lhs.reshape([16, 128, 8]).transpose([1, 0, 2]).reshape([128, 128]);
                let columns = rhs.reshape([16, 128, 8]).transpose([0, 2, 1]).reshape([128, 128]);
                total += rows.dot::<f32>(columns);
            }
            product.store(total);
        }
    };
}

product!(local_product,);
product!(paired_product, #[input(peer = right)] other: &Array,);

/// Each row window stays within one shard. The dot and the stored values are independent of the absolute row.
#[kernel(
    crate = "ryft_kernels",
    grid(row = grouped(2 * (left.shape()[0] / 128), 2), column = right.shape()[1] / 128),
)]
pub(super) fn gathered_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(gather = left, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
    #[output(
        data_type = F32, shape = [2 * left.shape()[0], right.shape()[1]],
        block = [128, 128], index = [row, column],
    )]
    product: &mut Array,
) {
    let tiles = gathered.tiles([128, 128]).pad(0.0);
    let weights = right.tiles([128, 128]).pad(0.0);
    let mut total = zeros::<f32>([128, 128]);
    for step in 0..left.shape()[1] / 128 {
        total += tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
    }
    product.store(total);
}

/// Use a pair of coordinated streams for the same arithmetic and output ownership as `gathered_product`.
#[kernel(
    crate = "ryft_kernels",
    grid(row = grouped(2 * (left.shape()[0] / 128), 2), column = right.shape()[1] / 128),
)]
pub(super) fn pipeline_product<const STAGES: usize, const RESULTS: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
    #[input(gather = left, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
    #[output(
        data_type = F32, shape = [2 * left.shape()[0], right.shape()[1]],
        block = [128, 128], index = [row, column],
    )]
    output: &mut Array,
) {
    let mut total = zeros::<f32>([128, 128]);
    #[pipeline(left.shape()[1] / 128, stages = STAGES, results = RESULTS)]
    for (_, (a, b)) in (gathered.chunks(1, 128), right.chunks(0, 128)) {
        let partial = a.dot::<f32>(b);
        total += partial;
    }
    output.store(total);
}

/// Returns the loop trip count and column tile count if the canonical program agrees exactly. Bound all offsets used by
/// immediate operands and require complete pairs of row tiles.
fn geometry(kernel: &VerifiedKernel<'_>, peer: Option<&PeerKernel>) -> Option<(usize, usize)> {
    let definition = kernel.definition();
    let parameters = definition.operation().parameters();
    if parameters.len() != 3 + usize::from(peer.is_some()) {
        return None;
    }

    let left = parameters[0].r#type();
    let right = parameters[1].r#type();
    let gathered = peer.is_some_and(|kernel| kernel.gathered_input().is_some());
    let left_shape = left.static_dimensions()?;
    let right_shape = right.static_dimensions()?;

    let (rows, steps, columns) = if gathered {
        let [m, k] = left_shape[..] else { return None };
        let [depth, n] = right_shape[..] else { return None };
        if k != depth || !m.is_multiple_of(128) || !k.is_multiple_of(128) || !n.is_multiple_of(128) {
            return None;
        }
        (m / 128, k / 128, n / 128)
    } else {
        let [rows, steps, 16384] = left_shape[..] else { return None };
        let [columns, depth, 16384] = right_shape[..] else { return None };
        if depth != steps {
            return None;
        }
        (rows, steps, columns)
    };

    if rows == 0
        || !rows.is_multiple_of(2)
        || steps == 0
        || columns == 0
        || steps > i32::MAX as usize / 32768
        || columns > i32::MAX as usize / 65536
        || rows > i32::MAX as usize / 128
    {
        return None;
    }

    let a = ArrayType::new_static(DataType::BF16, left_shape);
    let b = ArrayType::new_static(DataType::BF16, right_shape);
    let expected = if let Some(peer) = peer {
        let canonical = if gathered {
            gathered_product::definition(&a, &b).ok()?
        } else {
            paired_product::definition(&a, &b).ok()?
        };
        if canonical.peers() != peer.peers() {
            return None;
        }
        canonical.definition().semantic_key().ok()?
    } else {
        local_product::definition(&a, &b).ok()?.semantic_key().ok()?
    };

    (definition.semantic_key().ok()? == expected).then_some((steps, columns))
}

/// Bind the assembly only to the independently checked specification. Preserve the physical ABI for local panels
/// and append two full-matrix tensor maps and a logical program offset for the dense gather.
pub(super) fn bind(peer: &PeerKernel, schedule: &KernelSchedule) -> PtxKernel {
    let kernel = peer.definition().verify().unwrap();
    let (steps, columns) = geometry(&kernel, Some(peer)).expect("unexpected native product definition");
    let gathered = peer.gathered_input().is_some();

    let programs = if gathered {
        peer.programs_per_shard().unwrap()
    } else {
        kernel.definition().operation().grid().parallel_count().unwrap()
    };

    let tiles = schedule.persistent_workers().map(|workers| {
        assert!(gathered);
        shard_tiles(programs, steps, workers).unwrap()
    });

    let blocks = schedule.persistent_workers().map_or(programs, |workers| workers.get().min(programs));
    let launch =
        CudaKernelLaunchDimensions::new([blocks.try_into().unwrap(), 1, 1], BLOCK, SHARED_MEMORY_BYTES).unwrap();
    let maps = if gathered { [2, 1].map(|parameter| PtxTensorMap::new(parameter, [128, 64])).to_vec() } else { vec![] };

    let artifact = CudaKernelArtifact::new(
        CudaArtifactFormat::Ptx,
        source(steps, columns, Some(peer), tiles).into_bytes(),
        "ryft_cutile_kernel",
        "sm_100a",
        launch,
        PtxKernel::abi(&kernel, gathered, maps.len()).unwrap(),
    )
    .unwrap();

    // SAFETY: The exact definition and binding checks above establish complete aligned tiles, ordered contraction
    // and disjoint stores. The dense entry uses the flattened program offset to select only the current shard.
    unsafe { PtxKernel::bind_peer(peer, artifact, gathered, maps) }.unwrap()
}

/// Returns the tile count if the busiest worker's step counter and the grid stride both fit in 32 bits.
fn shard_tiles(tiles: usize, steps: usize, workers: NonZeroUsize) -> Option<u32> {
    u32::try_from(tiles.div_ceil(workers.get()).checked_mul(steps)?).ok()?;
    u32::try_from(tiles).ok()
}

/// Selects one of two instruction sequences at each marked site in the PTX template.
fn select(template: &str, first: &str, second: &str, use_first: bool) -> String {
    let mut sections = template.split(first);
    let mut program = String::from(sections.next().unwrap());
    for section in sections {
        let (left, rest) = section.split_once(second).unwrap();
        let (right, common) = rest.split_once("$both").unwrap();
        program.push_str(if use_first { left } else { right });
        program.push_str(common);
    }
    program
}

/// Emits instructions with register tuples and immediate operands that depend on the tile dimensions.
fn source(steps: usize, columns: usize, peer: Option<&PeerKernel>, tiles: Option<u32>) -> String {
    let gathered = peer.is_some_and(|kernel| kernel.gathered_input().is_some());
    let peer = if gathered {
        ".param .u64 gathered, .param .u32 d0, .param .u32 d1, .param .u32 d2, .param .u32 d3,"
    } else if peer.is_some() {
        ".param .u64 other, .param .u32 d0, .param .u32 d1, .param .u32 d2, \
         .param .u32 d3, .param .u32 d4, .param .u32 d5,"
    } else {
        ""
    };
    let mut next = String::from(
        "add.u32 slot, slot, 1;
    setp.eq.u32 wrap, slot, 3;
    @wrap mov.u32 slot, 0;
    @wrap xor.b32 phase, phase, 1;
    add.u32 step, step, 1;",
    );
    if tiles.is_none() {
        write!(next, "\n    setp.lt.u32 more, step, {steps};").unwrap();
    }
    let mut dot = String::new();
    for i in 0..8 {
        if i != 0 {
            // A swizzled 128-byte row contains four 16-wide slices. Advance to the second 16 KiB half after the fourth
            // instruction. On the right, advance 16 rows per instruction.
            let (lhs, rhs) = match (gathered, i) {
                (false, _) => (256, 256),
                (true, 4) => (1024 - 6, 128),
                (true, _) => (2, 128),
            };
            writeln!(dot, "add.u64 lhs, lhs, {lhs}; add.u64 rhs, rhs, {rhs};").unwrap();
        }
        writeln!(dot, "tcgen05.mma.cta_group::1.kind::f16 [product], lhs, rhs, descriptor, accumulate;").unwrap();
        if i == 0 {
            writeln!(dot, "mov.pred accumulate, 1;").unwrap();
        }
    }

    let mut zero = String::new();
    let mut sum = String::new();
    let mut store = String::new();
    let values = (0..32).map(|i| format!("value{i}")).collect::<Vec<_>>().join(",");
    for chunk in 0..4 {
        let offset = (chunk / 2) * (16 << 16) + chunk % 2 * 64;
        writeln!(sum, "tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{values}}}, [source+{offset}];").unwrap();
        writeln!(sum, "tcgen05.wait::ld.sync.aligned;").unwrap();
        for i in 0..16 {
            let k = chunk * 16 + i;
            writeln!(zero, "mov.b64 total{k}, 0;").unwrap();
            writeln!(sum, "mov.b64 pair, {{value{}, value{}}};", 2 * i, 2 * i + 1).unwrap();
            writeln!(sum, "add.rn.f32x2 total{k}, total{k}, pair;").unwrap();

            let row = (k / 32) * 16 + (k % 2) * 8;
            let offset = row * columns * 512 + k / 2 % 16 * 32;
            writeln!(store, "st.global.cs.b64 [address+{offset}], total{k};").unwrap();
        }
    }

    // Issue a complete cycle at a time. Constant slot addresses let the assembler prepare the descriptors before the
    // copies arrive. Only the matrix warp needs this unrolling. Keep the other loops compact.
    let template = select(include_str!("product.ptx"), "$panels", "$dense", !gathered);
    let template = select(&template, "$cyclic", "$single", tiles.is_some());
    let (prefix, rest) = template.split_once("$decode").unwrap();
    let (position, rest) = rest.split_once("$decoded").unwrap();
    let (template, stages) = rest.split_once("$stage").unwrap();
    let (body, suffix) = stages.split_once("$end").unwrap();
    let mut program = format!("{prefix}{position}{template}");
    let rounds = steps / 3 * 3;
    if tiles.is_some() {
        // A final wave may assign fewer tiles to some blocks. Each block finishes after exactly its last product, even
        // if it does not fill all three slots of the final cycle.
        for slot in 0..3 {
            writeln!(program, "{{ mov.u32 slot, {slot}; {body} }}").unwrap();
            writeln!(program, "add.u32 step, step, 1; setp.ge.u32 complete, step, limit; @complete bra FINISH;")
                .unwrap();
        }
        writeln!(program, "xor.b32 phase, phase, 1; bra ISSUE;").unwrap();
    } else if rounds > 0 {
        for slot in 0..3 {
            writeln!(program, "{{ mov.u32 slot, {slot}; {body} }}").unwrap();
        }
        writeln!(program, "xor.b32 phase, phase, 1; add.u32 step, step, 3;").unwrap();
        writeln!(program, "setp.lt.u32 more, step, {rounds}; @more bra ISSUE;").unwrap();
    }

    if tiles.is_none() {
        for slot in 0..steps % 3 {
            writeln!(program, "{{ mov.u32 slot, {slot}; {body} }}").unwrap();
        }
    }

    program.push_str(suffix);

    let origin = if gathered { "mul.lo.u32 row, row, 128; mul.lo.u32 col, col, 128; add.u32 n2, col, 64;" } else { "" };

    program
        .replace("$position", position)
        .replace("$shard", if gathered { "ld.param.u32 tmp, [first_program]; add.u32 index, index, tmp;" } else { "" })
        .replace("$origin", origin)
        .replace("$steps", &steps.to_string())
        .replace("$last", &(tiles.unwrap_or(1) - 1).to_string())
        .replace("$depth", if tiles.is_some() { "part" } else { "step" })
        .replace("$a", if gathered { "" } else { ".param .u32 a4, .param .u32 a5," })
        .replace("$b", if gathered { "" } else { ".param .u32 b4, .param .u32 b5," })
        .replace(
            "$maps",
            if gathered { ", .param .u64 rows, .param .u64 weights, .param .u32 first_program" } else { "" },
        )
        .replace("$lhs", if gathered { "0x4000404000000000" } else { "0x400800800000" })
        .replace("$rhs", if gathered { "0x4000404004000800" } else { "0x400800800800" })
        .replace("$descriptor", if gathered { "0x08210490" } else { "0x08200490" })
        .replace("$peer", peer)
        .replace("$columns", &columns.to_string())
        .replace("$width", &(columns * 512).to_string())
        .replace("$stride", &(steps * 32768).to_string())
        .replace("$next", &next)
        .replace("$dot", &dot)
        .replace("$zero", &zero)
        .replace("$sum", &sum)
        .replace("$store", &store)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, Reshape, Transpose, bf16};
    use ryft_kernels::PeerBinding;

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use ryft_cuda::collectives::{CudaCollectiveSchedule, CudaPeerKernel};
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use ryft_cuda::kernels::cutile::{Compiler, Options, Target};
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    use ryft_kernels::KernelPending;

    use super::*;

    /// Distinct row scales make swapping ranks observable.
    const SCALES: [f32; 2] = [0.5, -0.25];

    /// Build the two input layouts directly from dense matrices. Each tile stores the contraction groups first,
    /// followed by the row or column and then the eight values within the group.
    fn panel_inputs(steps: usize) -> [[Array; 2]; 2] {
        let depth = steps * 128;
        let mut weights = vec![bf16::ZERO; depth * 384];
        for column in 0..384 {
            // In even columns the second product rounds away the eighth before the large terms cancel.
            if steps > 1 && column % 2 == 0 {
                weights[column] = bf16::from_f32(268435456.0);
                weights[128 * 384 + column] = -weights[column];
            }
            weights[(steps.min(2) * 128 - 1) * 384 + column] = bf16::from_f32(0.125);
            for step in 2..steps {
                weights[(step * 128 + 127) * 384 + column] = bf16::from_f32((column % 127 + 1) as f32);
            }
        }

        let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [steps, 16, 8, 3, 128]), &weights)
            .unwrap()
            .transpose([3, 0, 1, 4, 2])
            .unwrap()
            .reshape([3, steps, 16384])
            .unwrap();
        SCALES.map(|scale| {
            let values = (0..256 * depth).map(|i| bf16::from_f32(scale * (i / depth + 1) as f32)).collect::<Vec<_>>();
            let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 128, steps, 16, 8]), &values)
                .unwrap()
                .transpose([0, 2, 3, 1, 4])
                .unwrap()
                .reshape([2, steps, 16384])
                .unwrap();
            [left, right.clone()]
        })
    }

    /// Check every result against the independently rounded products, including any steps after cancellation.
    fn check_product(result: &Array, steps: usize, scale: f32) {
        assert_eq!(*result.r#type(), ArrayType::new_static(DataType::F32, [256, 384]));
        for (i, actual) in result.elements::<f32>().unwrap().into_iter().enumerate() {
            let row = scale * (i / 384 + 1) as f32;
            let tail = (steps.saturating_sub(2) * (i % 384 % 127 + 1)) as f32;
            let residual = if steps == 1 || i % 2 == 1 { 0.125 } else { 0.0 };
            assert_eq!(actual, row * (tail + residual));
        }
    }

    #[test]
    fn test_shard_tiles() {
        // At 16,384 steps per tile, the longer of two uneven assignments would take exactly 2³² steps.
        let workers = NonZeroUsize::new(2).unwrap();
        assert_eq!(shard_tiles(524286, 16384, workers), Some(524286));
        assert_eq!(shard_tiles(524287, 16384, workers), None);
        assert_eq!(shard_tiles(usize::MAX, 2, NonZeroUsize::MIN), None);
    }

    #[test]
    fn test_local_product() {
        let [inputs, _] = panel_inputs(2);
        let kernel = local_product::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
        let outputs = kernel.interpret(inputs.into(), 6).unwrap();
        check_product(&outputs[0], 2, SCALES[0]);
    }

    #[test]
    fn test_geometry() {
        #[kernel(crate = "ryft_kernels", grid(row = grouped(left.shape()[0], 2), column = right.shape()[0]))]
        fn transposed(
            #[input(data_type = BF16, rank = 3)] left: &Array,
            #[input(data_type = BF16, rank = 3)] right: &Array,
            #[input(peer = right)] other: &Array,
            #[output(
                data_type = F32, shape = [left.shape()[0] * 128, right.shape()[0] * 128],
                block = [128, 128], index = [row, column],
            )]
            product: &mut Array,
        ) {
            let a = left.tiles([1, 1, 16384]).pad(0.0);
            let b = right.tiles([1, 1, 16384]).pad(0.0);
            let mut total = zeros::<f32>([128, 128]);
            for step in 0..left.shape()[1] {
                let lhs = b.load([column, step, 0]);
                let rhs = a.load([row, step, 0]);
                let rows = lhs.reshape([16, 128, 8]).transpose([1, 0, 2]).reshape([128, 128]);
                let columns = rhs.reshape([16, 128, 8]).transpose([0, 2, 1]).reshape([128, 128]);
                total += rows.dot::<f32>(columns);
            }
            product.store(total);
        }

        let input = ArrayType::new_static(DataType::BF16, [2, 7, 16384]);
        let local = local_product::definition(&input, &input).unwrap();
        assert_eq!(geometry(&local.verify().unwrap(), None), Some((7, 2)));

        // The same dot, input types and grid can describe a different program or require padding on the right.
        let other = transposed::definition(&input, &input).unwrap();
        assert_eq!(geometry(&other.definition().verify().unwrap(), Some(&other)), None);
        let short = ArrayType::new_static(DataType::BF16, [2, 6, 16384]);
        let padded = local_product::definition(&input, &short).unwrap();
        assert_eq!(geometry(&padded.verify().unwrap(), None), None);

        let paired = paired_product::definition(&input, &input).unwrap();
        let kernel = paired.definition().verify().unwrap();
        assert_eq!(geometry(&kernel, Some(&paired)), Some((7, 2)));
        let binding = PeerBinding::Input { parameter: 2, source: 0 };
        let rebound = PeerKernel::new(paired.definition().clone(), vec![binding]).unwrap();
        assert_eq!(geometry(&kernel, Some(&rebound)), None);

        // Matching shapes alone cannot establish which matrix the peer supplies. The grid also needs complete row pairs
        // within each shard, even when the combined number of rows is divisible by two.
        let square = ArrayType::new_static(DataType::BF16, [256, 256]);
        let product = gathered_product::definition(&square, &square).unwrap();
        let kernel = product.definition().verify().unwrap();
        assert_eq!(geometry(&kernel, Some(&product)), Some((2, 2)));
        let binding = PeerBinding::GatheredInput { parameter: 2, source: 1, chunk_elements: None };
        let rebound = PeerKernel::new(product.definition().clone(), vec![binding]).unwrap();
        assert_eq!(geometry(&kernel, Some(&rebound)), None);
        let half = ArrayType::new_static(DataType::BF16, [128, 256]);
        let odd = gathered_product::definition(&half, &square).unwrap();
        assert_eq!(geometry(&odd.definition().verify().unwrap(), Some(&odd)), None);
    }

    #[test]
    fn test_bind() {
        let square = ArrayType::new_static(DataType::BF16, [256, 256]);
        let product = gathered_product::definition(&square, &square).unwrap();
        let kernel = product.definition().verify().unwrap();
        assert_eq!(product.programs_per_shard(), Some(4));
        for tiles in [None, Some(4)] {
            let text = source(2, 2, Some(&product), tiles);
            assert!(!text.contains('$'));
            assert!(text.contains("ld.param.u32 tmp, [first_program]"));
            assert!(text.contains("tcgen05.mma.cta_group::1"));
            assert!(text.contains("cp.async.bulk.tensor.2d"));
        }
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::MIN);
        let binding = bind(&product, &schedule);
        assert_ne!(binding, bind(&product, &KernelSchedule::new()));
        assert_eq!(PtxKernel::abi(&kernel, true, 2).unwrap().parameters().len(), 23);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires a CUDA 13.5 toolkit and two NVLink-connected SM 10.0 GPUs"]
    fn test_gathered_product_gpu() {
        let compiler = Compiler::from_env();
        let target = Target::new(10, 0).unwrap();
        // A single contraction, a short final wave and a tile boundary in the middle of a three-slot cycle.
        for (depth, workers) in [(128, None), (640, None), (128, Some(1)), (640, Some(4))] {
            let inputs = [1u32, 12345].map(|mut state| {
                let mut values = |count| {
                    (0..count)
                        .map(|_| {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            let bits = ((state >> 16) as u16 & 0x807f) | ((105 + state % 44) as u16) << 7;
                            bf16::from_bits(bits)
                        })
                        .collect()
                };
                [
                    Array::matrix(256, depth, values(256 * depth)).unwrap(),
                    Array::matrix(depth, 384, values(depth * 384)).unwrap(),
                ]
            });
            let peer = gathered_product::definition(&inputs[0][0].r#type(), &inputs[0][1].r#type()).unwrap();
            let mut schedule = KernelSchedule::new();
            if let Some(count) = workers {
                schedule = schedule.with_persistent_workers(NonZeroUsize::new(count).unwrap());
            }
            let run = |program: &PeerKernel, options, schedule| {
                let compiled = compiler.compile_peer_with_options(program, target, &options, &schedule).unwrap();
                // SAFETY: The test owns the NVLink pair and uses a checked definition and trusted local compiler.
                let mut session = unsafe { CudaPeerKernel::new([1, 0], compiled) }.unwrap();
                let generation = session.upload([&inputs[0], &inputs[1]]).unwrap();
                let outputs = [CudaCollectiveSchedule::Serial, CudaCollectiveSchedule::Overlapped].map(|order| {
                    session.submit_with_schedule(generation, order).unwrap().r#await().unwrap();
                    [0, 1].map(|rank| session.download(generation, rank).unwrap())
                });
                session.shutdown().unwrap();
                outputs
            };
            let expected = run(&peer, Options::new(), KernelSchedule::new());
            let check = |program: &PeerKernel, options, schedule| {
                let actual = run(program, options, schedule);
                for (actual, expected) in actual.iter().flatten().zip(expected.iter().flatten()) {
                    assert_eq!(actual.len(), 2);
                    for (output, reference) in actual.iter().zip(expected) {
                        assert_eq!(output.r#type(), reference.r#type());
                        assert!(output.storage_bytes() == reference.storage_bytes());
                    }
                }
            };
            check(&peer, Options::new().with_ptx(bind(&peer, &schedule)), schedule.clone());
            let pipeline =
                pipeline_product::definition::<3, 3>(&inputs[0][0].r#type(), &inputs[0][1].r#type()).unwrap();
            let binding = PtxKernel::matrix_pipeline::<2, 2, 3, 3>(&pipeline, &schedule).unwrap();
            check(&pipeline, Options::new().with_ptx(binding), schedule.clone());
            check(&pipeline, Options::new(), KernelSchedule::new());

            // Exercise independent input and product slot reuse on the partial final wave.
            if workers == Some(4) {
                macro_rules! check_depths {
                    ($stages:literal, $($results:literal),+) => {
                        $({
                            let pipeline = pipeline_product::definition::<$stages, $results>(
                                &inputs[0][0].r#type(), &inputs[0][1].r#type(),
                            ).unwrap();
                            let binding = PtxKernel::matrix_pipeline::<2, 2, $stages, $results>(
                                &pipeline, &schedule,
                            ).unwrap();
                            check(&pipeline, Options::new().with_ptx(binding), schedule.clone());
                        })+
                    };
                }
                check_depths!(1, 1, 2, 3, 4);
                check_depths!(2, 1, 2, 3, 4);
                check_depths!(3, 1, 2, 4);
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires a CUDA 13.5 toolkit and two NVLink-connected SM 10.0 GPUs"]
    fn test_lower_panel_product_gpu() {
        let compiler = Compiler::from_env();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();

        // Include a loop shorter than a cycle, a full cycle and both tails after reusing the slots.
        for steps in [1usize, 2, 3, 7, 8] {
            let inputs = panel_inputs(steps);
            let paired = paired_product::definition(&inputs[0][0].r#type(), &inputs[0][1].r#type()).unwrap();
            let options = Options::new().with_ptx(bind(&paired, &schedule));
            let compiled = compiler.compile_peer_with_options(&paired, target, &options, &schedule).unwrap();
            assert_eq!(compiled.artifact().launch_dimensions().block(), BLOCK);

            // SAFETY: The test owns both NVLink devices and trusts the installed toolkit.
            let mut session = unsafe { CudaPeerKernel::new([0, 1], compiled) }.unwrap();
            let generation = session.upload([&inputs[0], &inputs[1]]).unwrap();
            session.submit(generation).unwrap().r#await().unwrap();
            for (rank, scale) in SCALES.into_iter().enumerate() {
                let result = session.download(generation, rank).unwrap();
                check_product(&result[0], steps, scale);
            }

            session.shutdown().unwrap();
        }
    }
}
