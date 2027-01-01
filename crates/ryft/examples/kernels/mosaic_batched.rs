//! Pipeline a batch of BF16 matrix products with one FP32 accumulator per output tile. The example compiles
//! the three contraction shapes used by segmented attention and its pullback for two head widths. It requires
//! no GPU and allocates no input arrays.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features mosaic --example kernels_mosaic_batched
//! ```

use std::error::Error;
use std::num::NonZeroUsize;
use std::slice;

use ryft::kernels::{
    BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition,
    KernelOperation, KernelParameterAccess, KernelSchedule, MappingExpression, ParameterWindow,
};
use ryft::mosaic::kernels::gpu::{
    Accumulation, Compiler, GpuOperation, Launch, MatrixRef, Options, Target, TmemOperation,
};
use ryft::{ArrayType, Compare, Context, DataType, ReferenceWrite};

/// Each input consists of consecutive matrices in row-major order. Folding the batch into the first axis
/// keeps both input windows two-dimensional, so the compiler can stage each tile with a single tensor copy.
fn product(batch: usize, m: usize, n: usize, k: usize) -> Result<KernelDefinition<GpuOperation>, Box<dyn Error>> {
    use DataType::{BF16, F32};
    use KernelParameterAccess::{ReadOnly, WriteOnly};
    use MappingExpression::{Constant, GridCoordinate};

    assert!(m > 0 && n > 0 && k > 0 && m.is_multiple_of(128) && n.is_multiple_of(128) && k.is_multiple_of(64));
    let grid = Grid::new(vec![GridAxis::parallel(batch * (m / 128)), GridAxis::parallel(n / 128)])?;
    let row = GridCoordinate(0);
    let column = GridCoordinate(1);

    // Every group of m / 128 consecutive row blocks shares one right operand. Each output block still has
    // exactly one writer. The quotient changes the block index, so it advances by k rows between batches.
    let group = row.clone() / Constant(m / 128);
    let parameters = [
        ([batch * m, k], [128, k], [row.clone(), Constant(0)], ReadOnly, BF16),
        ([batch * k, n], [k, 128], [group, column.clone()], ReadOnly, BF16),
        ([batch * m, n], [128, 128], [row, column], WriteOnly, F32),
    ]
    .map(|(shape, block, indices, access, data_type)| {
        let window = ParameterWindow::BlockIndices {
            block_shape: block.to_vec(),
            boundary: BoundaryPolicy::InBounds,
            indices: indices.to_vec(),
        };
        (ArrayType::new_static(data_type, shape), access, window)
    });
    let call = KernelCallOperation::from_windows(grid, parameters.to_vec(), vec![])?;
    let operation = |op: TmemOperation| KernelOperation::Extension(GpuOperation::Tmem(op.into()));
    let definition = KernelDefinition::trace(call, |(references, _)| {
        let [left, right, output] = references.as_slice() else { unreachable!() };
        let context = output.context();
        let allocate = TmemOperation::Allocate { rows: 128, columns: 128, data_type: F32 };
        let accumulator = context.bind(operation(allocate), vec![], &[])?.remove(0);

        // The first product initializes the allocation. Later products add to it in increasing contraction
        // order. The compiler can load future tiles while the current product is in flight.
        let state = vec![accumulator.clone(), left.clone(), right.clone()];
        context.for_loop(0..k / 64, None, state, |step, state| {
            let context = step.context();
            let zero = context.scalar::<i64>(0)?;
            let left = MatrixRef::tile(&state[1], [128, 64], [&zero, &step])?;
            let right = MatrixRef::tile(&state[2], [64, 128], [&step, &zero])?;
            let accumulate = step.greater_than(&zero)?;
            let mma = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
            let token = mma.issue(&left, &right, None, None, &state[0], Some(&accumulate))?;
            for completion in [TmemOperation::Commit, TmemOperation::Wait] {
                context.bind(operation(completion), vec![], slice::from_ref(&token))?;
            }
            Ok(state)
        })?;

        output.write(&MatrixRef::tmem(&accumulator)?.load()?)?;
        context.bind(operation(TmemOperation::Release), vec![], &[accumulator])?;
        Ok(())
    })?;
    Ok(definition)
}

fn main() -> Result<(), Box<dyn Error>> {
    let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
    let options = Options::default().with_tma(true).with_launch(Launch::new(192)?);
    let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());

    // Two heads share each set of keys. QK and dP use the first shape, PV and dQ the second, dK and dV
    // the third. The caller supplies the transposed operands in product order.
    for (batch, keys, channels) in [(4096, 1024, 256), (2560, 2048, 512)] {
        let queries = 2 * 128;
        for (m, n, k) in [(queries, keys, channels), (queries, channels, keys), (keys, channels, queries)] {
            let definition = product(batch, m, n, k)?;

            // With a zero enumeration budget the verifier must prove all window bounds symbolically.
            let kernel = definition.verify_with_limit(0)?;
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let name = report.settings().keys().find(|name| name.starts_with("product_loop[")).unwrap();
            report.require_applied(name)?;

            let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
            println!(
                "{} products of [{}, {}] by [{}, {}] use {} shared bytes",
                batch,
                m,
                k,
                k,
                n,
                compiled.shared_memory_bytes(),
            );
        }
    }
    Ok(())
}
