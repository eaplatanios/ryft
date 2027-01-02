//! Builds and serializes the host and device code of a Mosaic GPU kernel.
//!
//! This module emits everything around the kernel body and, once the body is complete, serializes the result for the
//! native Mosaic runtime. It runs during emission only. Planning has already chosen the buffer order, the shared memory
//! layout and the tensor maps. Use [`Compiler::module`](crate::kernels::gpu::Compiler::module) to inspect a generated
//! module.
//!
//! # Generated Module
//!
//! The host entry point `{kernel_name}_mosaic_gpu` accepts an XLA stream token and an array of buffer pointers.
//!
//! ```text
//!   ┌─ module {kernel_name} (compute capability as attributes) ─────────────────────────┐
//!   │  `mosaic_gpu_init_tma_desc`   declaration of the runtime's descriptor initializer │
//!   │  `global_scratch`             constant memory, sized by the runtime               │
//!   │  `dynamic_smem`               shared memory symbol, if the kernel uses any        │
//!   │  `__nv_fmodf`, `__nv_fmod`    declarations for floating-point remainders, if any  │
//!   │                                                                                   │
//!   │  ┌─ host function `{kernel_name}_mosaic_gpu`(stream token, buffers) ───────────┐  │
//!   │  │  1. for each array buffer    load `buffers[slot]` and wrap it in a memref   │  │
//!   │  │  2. for each tensor map      initialize one 128-byte TMA descriptor         │  │
//!   │  │  3. launch                   grid, block and cluster extents, shared bytes  │  │
//!   │  │     ┌─ device body `gpu.launch` ───────────────────────────────────────┐    │  │
//!   │  │     │  typed views of the shared allocation at their planned offsets   │    │  │
//!   │  │     │  addresses of the captured TMA descriptors                       │    │  │
//!   │  │     │  kernel body                                                     │    │  │
//!   │  │     └──────────────────────────────────────────────────────────────────┘    │  │
//!   │  └─────────────────────────────────────────────────────────────────────────────┘  │
//!   └───────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! A _slot_ is the position of a buffer in the native pointer array. Slots need not be consecutive because XLA inserts
//! an assertion token between the input and output buffers of some kernels. Each buffer retains its slot through
//! conversion to a _flat memref_ (i.e., a rank-1 memref of its elements in row-major order). The device body captures
//! these memrefs from the host function. The host initializes any TMA descriptors before launching the device body.
//!
//! # Device Block Arguments
//!
//! The launch supplies its indices and extents as block arguments, in triples. All work varies along the first (`x`)
//! coordinate of each triple.
//!
//!   | Block Arguments | Contents                                       | Present            |
//!   | --------------- | ---------------------------------------------- | ------------------ |
//!   | 0 to 2          | Block index in the launch grid (`x`, `y`, `z`) | Always             |
//!   | 3 to 5          | Thread index in the block (`x`, `y`, `z`)      | Always             |
//!   | 6 to 8          | Launch grid extents, in blocks                 | Always             |
//!   | 9 to 11         | Block extents, in threads                      | Always             |
//!   | 12 to 14        | Cluster index (`x`, `y`, `z`)                  | Clustered launches |
//!   | 15 to 17        | Launch grid extents, in clusters               | Clustered launches |
//!
//! The kernel body reads argument 3 as its thread index and argument 9 as the number of threads. A single block finds
//! its worker through arguments 0–2. A pair uses arguments 12–14 to select a group of programs. Argument 0 modulo the
//! cluster size selects the block within that group. X varies fastest in both coordinate systems.
//!
//! A persistent worker starts with its assigned program and advances by the number of workers. A
//! [dynamic grid](crate::kernels::gpu::scheduling::Schedule::with_dynamic_grid) claims an entire cluster at a time.
//! Every pair joins the claim even if its program lies beyond the end of the grid.
//!
//! # Serialization
//!
//! The compiler lowers NVGPU operations before serialization and leaves the launch intact. Mosaic moves the flat memref
//! descriptors into the launch before outlining, so the kernel can capture the underlying buffer pointers.

use ryft_core::{ArrayType, DataType};
use ryft_kernels::{GridExecution, VerifiedKernel};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::func::{CallProperties, FuncAttributes};
use ryft_mlir::dialects::gpu::{Dim3, LaunchProperties};
use ryft_mlir::dialects::llvm::Linkage;
use ryft_mlir::dialects::mosaic::gpu::{mosaic_gpu_serde_pass_manager, mosaic_gpu_serde_version};
use ryft_mlir::dialects::nvvm::{SetMaxRegisterAction, SharedSpace, WGMMA_MMA_ASYNC_OPERATION};
use ryft_mlir::dialects::{arith, builtin, func, gpu, llvm, memref, nvvm, scf};
use ryft_mlir::{
    Attribute, Block, Context, DetachedBlock, DialectHandle, Error as MlirError, Module, Operation, Size,
    SymbolVisibility, Type, TypeRef, UnknownLocationRef, Value, WalkOrder, WalkResult,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

use crate::kernels::gpu::lowering::memory::validate_tma_type;
use crate::kernels::gpu::lowering::pipeline::{panel_columns, swizzle_columns};
use crate::kernels::gpu::lowering::validation::validate_array;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Participants, Plan, SharedMemory, append};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::synchronization::StoreAction;
use crate::kernels::gpu::{Error, Launch, Target};

/// Size in bytes of one CUDA tensor map (i.e., one TMA descriptor) passed by value to the outlined kernel. The
/// descriptors count toward the kernel's parameter limit, which bounds how many copies a kernel can plan.
pub(super) const TMA_DESCRIPTOR_BYTES: usize = 128;

/// Shape and shared memory layout of the window that one TMA transfer moves between a global array and shared memory.
///
/// Planning selects a window for each transfer. [`build`] turns it into a tensor map on the host, and the device code
/// looks the descriptor up by the value that owns it together with its window. `Rows` and `Swizzled` hold the shape
/// `[rows, columns]` of the window in elements. They split the columns into groups, because a tensor map transfers at
/// most 256 elements along one axis, and they differ in the order in which the groups lie in shared memory. For a
/// window of two groups `A` and `B` this is:
///
/// ```text
///   global window         `Rows`                    `Swizzled`
///
///   row 0  │ A0 │ B0 │    A0 B0 A1 B1 A2 B2 …       A0 A1 A2 … B0 B1 B2 …
///   row 1  │ A1 │ B1 │    dense rows                every row of a group,
///   row 2  │ A2 │ B2 │                              then the next group
/// ```
///
/// `Interleaved` is the variant of `Swizzled` that moves on to the next group after every eight rows. Shared memory
/// then holds `A0 … A7 B0 … B7 A8 … A15 B8 …`.
///
/// The tensor maps list the slowest axis first. Matrix parameters have shape `[height, pitch]`. The swizzle is given
/// in bytes.
///
///   | Variant       | Tensor Map Shape                        | Window                                  | Swizzle   |
///   | ------------- | --------------------------------------- | --------------------------------------- | --------- |
///   | `Whole`       | Parameter shape                         | Parameter shape                         | None      |
///   | `Gather`      | `[height, pitch]`                       | `[1, columns]`                          | None      |
///   | `Image`       | Parameter shape                         | `[pixels, channels]`                    | None      |
///   | `Rows`        | `[height, pitch / group, group]`        | `[rows, columns / group, group]`        | None      |
///   | `Swizzled`    | `[pitch / group, height, group]`        | `[columns / group, rows, group]`        | 32 to 128 |
///   | `Interleaved` | `[height / 8, pitch / group, 8, group]` | `[rows / 8, columns / group, 8, group]` | 64 or 128 |
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(super) enum TmaWindow {
    /// The entire dense parameter in its original shape. Explicit asynchronous copies use it, as does an atomic
    /// addition of a complete tile. Every extent is at most 256.
    Whole,

    /// Four independently selected rows share a start column. The tensor map describes one row.
    Gather(usize),

    /// Consecutive pixels in a channels-last image, with unit spatial strides and no swizzle.
    Image([usize; 2]),

    /// Consecutive rows of a potentially strided matrix, stored densely. A group has 256 columns, or all columns of a
    /// narrower window. Tile reductions from an ordinary shared array use it, and so do the copies of strided tiles in
    /// a cluster whose blocks [run one program each](Launch::with_blocks_per_program).
    Rows([usize; 2]),

    /// Groups of 32, 64 or 128 bytes per row with a matching swizzle. A group has as many columns as [`panel_columns`]
    /// returns, which is the widest of the three that divides the rows of the window. Product pipelines use it for the
    /// matrix inputs that the tensor cores read and for the slabs of a reduced product. Explicit products use it for
    /// the same inputs and for the slabs of a streamed store. WGMMA products use it for both inputs.
    Swizzled([usize; 2]),

    /// Swizzled groups as in [`Self::Swizzled`] that alternate after every eight rows. The number of rows and the first
    /// row must be multiples of eight. No window reaches the rows after the last complete set of eight. Adjacent groups
    /// of the same global rows arrive one after the other, which suits the row-major parameter better. The inputs of a
    /// product stream use it.
    Interleaved([usize; 2]),

    /// A matrix with several logical rows packed into each physical row. The view has dimensions
    /// `[height, pitch / channels, channels]` and the box selects `members` consecutive logical rows in each of `rows`
    /// physical rows. The 128-byte swizzle runs across the logical rows in order.
    PackedRows { rows: usize, members: usize, channels: usize },

    /// Reads a logical matrix of `shape` from `members` adjacent rows of `channels` elements in each physical row. The
    /// outermost axis selects a 128-byte panel. Within a panel the member varies faster than the physical row, giving
    /// the same shared layout as [`Self::Swizzled`].
    Folded { shape: [usize; 2], members: usize, channels: usize },
}

/// Builds a Mosaic GPU module using the native runtime's host buffer ABI.
///
/// Returns the unserialized module, whose structure the [module documentation](self) illustrates. The lowering entry
/// point calls this function once per kernel with a `body` callback that emits the device code. This function
/// terminates the launch block afterwards.
///
/// Block arguments 0–11 are `block_id.{x,y,z}`, `thread_id.{x,y,z}`, `grid_dim.{x,y,z}`, and `block_dim.{x,y,z}`.
/// Clustered launches append cluster IDs and grid dimensions in clusters. Arguments 15–17 lower to PTX `%nclusterid`,
/// which counts clusters along each axis.
///
/// Global and shared memrefs are flat, with one element for scalar arrays. Shared buffers are typed views into one
/// dynamic allocation at their planned byte offsets. The launch captures all descriptors by value through the pinned
/// native Mosaic ABI.
///
/// # Parameters
///
///   - `mlir_context`: Context that owns the module.
///   - `target`: Supplies the compute capability.
///   - `launch`: Supplies the threads per block and the blocks per cluster.
///   - `kernel_name`: Name of the module and prefix of the host entry point.
///   - `buffer_layout`: Pairs of a slot in the native pointer array and the static, dense row-major type of the buffer.
///     Untiled explicit row-major layouts are accepted.
///   - `shared_memory`: Planned layout of the shared allocation of each block.
///   - `tma_sources`: Pairs of an index into `buffer_layout` and the window that the descriptor transfers.
///   - `grid`: Launch grid extents in physical blocks. The first extent must be divisible by the blocks per cluster.
///   - `body`: Receives the launch block, the global memrefs in the order of `buffer_layout`, the shared memrefs in the
///     order of the planned buffers and the descriptor pointers in the order of `tma_sources`.
///
/// # Errors
///
/// Returns [`Error::Invalid`] if the grid or a slot exceeds the native limits, if the grid does not consist of complete
/// clusters or if a TMA source index is out of bounds. Errors from type validation and from `body` propagate.
#[allow(clippy::too_many_arguments)]
pub(super) fn build<'c, 't, B>(
    mlir_context: &'c Context<'t>,
    target: &Target,
    launch: Launch,
    kernel_name: &str,
    buffer_layout: &[(usize, ArrayType)],
    shared_memory: &SharedMemory,
    tma_sources: &[(usize, TmaWindow)],
    grid: [usize; 3],
    body: B,
) -> Result<Module<'c, 't>, Error>
where
    B: FnOnce(
        &mut DetachedBlock<'c, 't>,
        &[KernelValue<'c, 't>],
        &[KernelValue<'c, 't>],
        &[KernelValue<'c, 't>],
    ) -> Result<(), Error>,
{
    if buffer_layout.len() > i32::MAX as usize
        || buffer_layout.iter().any(|(slot, _)| *slot > i32::MAX as usize)
        || grid.iter().any(|size| *size == 0 || *size > i64::MAX as usize)
    {
        return Err(Error::Invalid { message: "buffer layout or launch grid exceeds native ABI limits".to_owned() });
    }

    if !grid[0].is_multiple_of(launch.blocks_per_cluster() as usize) {
        return Err(Error::Invalid { message: "physical grid must be divisible by the cluster dimensions".to_owned() });
    }

    mlir_context.load_dialect(DialectHandle::mosaic_gpu()?)?;

    let compute_capability = target.compute_capability();
    let clustered = launch.blocks_per_cluster() != 1;
    let block = [launch.threads_per_block() as usize, 1, 1];
    let location = mlir_context.unknown_location();
    let module = mlir_context.module(location)?;

    let i32_type = mlir_context.signless_integer_type(32);
    let index_type = mlir_context.index_type();
    let pointer_type = mlir_context.llvm_pointer_type(0)?.as_ref();
    let i64_type = mlir_context.signless_integer_type(64).as_ref();

    let mut module_operation = module.as_operation()?;
    module_operation.set_attribute("sym_name", mlir_context.string_attribute(kernel_name));
    module_operation
        .set_attribute("mosaic_gpu.arch_major", mlir_context.integer_attribute(i32_type, compute_capability.0 as i64));
    module_operation
        .set_attribute("mosaic_gpu.arch_minor", mlir_context.integer_attribute(i32_type, compute_capability.1 as i64));

    // Every kernel declares the TMA descriptor initializer and a scratch global in constant memory.
    // The runtime supplies its size.
    if tma_sources.iter().any(|(_, window)| matches!(window, TmaWindow::Image(_))) {
        let arguments = [
            pointer_type,
            pointer_type,
            i64_type,
            i64_type,
            pointer_type,
            pointer_type,
            i64_type,
            pointer_type,
            pointer_type,
            i64_type,
            i64_type,
            pointer_type,
        ];
        module.body()?.append_operation(func::func(
            "mosaic_gpu_init_tma_im2col_desc",
            FuncAttributes {
                arguments: arguments.into_iter().map(Into::into).collect(),
                visibility: SymbolVisibility::Private,
                ..Default::default()
            },
            mlir_context.region(),
            location,
        )?)?;
    }

    let descriptor_initializer_arguments =
        [pointer_type, pointer_type, i64_type, i64_type, pointer_type, pointer_type, i64_type, pointer_type];
    module.body()?.append_operation(func::func(
        "mosaic_gpu_init_tma_desc",
        FuncAttributes {
            arguments: descriptor_initializer_arguments.iter().copied().map(Into::into).collect(),
            visibility: SymbolVisibility::Private,
            ..Default::default()
        },
        mlir_context.region(),
        location,
    )?)?;

    let scratch_type = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 0)?;
    module.body()?.append_operation(llvm::global(
        mlir_context.type_attribute(scratch_type).as_ref(),
        false,
        mlir_context.string_attribute("global_scratch").as_ref(),
        mlir_context.llvm_linkage_attribute(Linkage::External)?.as_ref(),
        false,
        false,
        false,
        None,
        None,
        Some(mlir_context.integer_attribute(i32_type, 4).as_ref()),
        None,
        None,
        None,
        None,
        None,
        None,
        mlir_context.region(),
        location,
    )?)?;

    // The host entry point takes the XLA stream token followed by the array of buffer pointers.
    let mut function_block = mlir_context.block(&[(pointer_type, location), (pointer_type, location)]);
    let token_pointer = function_block.argument(0)?.as_ref();
    let buffers = function_block.argument(1)?.as_ref();
    let token_type = mlir_context.gpu_async_token_type()?.as_ref();
    let token =
        append(&mut function_block, builtin::unrealized_conversion_cast(&[token_pointer], &[token_type], location)?)?;

    let mut globals = Vec::with_capacity(buffer_layout.len());
    for (slot, r#type) in buffer_layout {
        globals.push(kernel_argument(mlir_context, &mut function_block, buffers, *slot, r#type, location)?);
    }

    let mut dimensions = Vec::with_capacity(6);
    for size in grid.into_iter().chain(block) {
        let size = mlir_context.integer_attribute(index_type, size as i64);
        dimensions.push(append(&mut function_block, arith::constant(size, location)?)?);
    }

    let dynamic_shared_memory_size = append(
        &mut function_block,
        arith::constant(mlir_context.integer_attribute(i32_type, shared_memory.bytes as i64), location)?,
    )?;

    let cluster_dimensions = if clustered {
        let mut dimensions = Vec::with_capacity(3);
        for size in [launch.blocks_per_cluster(), 1, 1] {
            dimensions.push(append(
                &mut function_block,
                arith::constant(mlir_context.integer_attribute(index_type, size as i64), location)?,
            )?);
        }

        Some(Dim3 { x: dimensions[0], y: dimensions[1], z: dimensions[2] })
    } else {
        None
    };

    let launch_types = [(index_type.as_ref(), location); 18];
    let mut launch_block = mlir_context.block(if clustered { &launch_types } else { &launch_types[..12] });
    let shared = dynamic_shared_memory(&module, &mut launch_block, shared_memory)?;
    let descriptors = tma_descriptors(
        mlir_context,
        &mut function_block,
        &mut launch_block,
        buffers,
        buffer_layout,
        tma_sources,
        location,
    )?;

    body(&mut launch_block, &globals, &shared, &descriptors)?;
    launch_block.append_operation(gpu::terminator(location)?)?;

    function_block.append_operation(gpu::launch(
        LaunchProperties {
            async_dependencies: vec![token],
            grid_size: Dim3 { x: dimensions[0], y: dimensions[1], z: dimensions[2] },
            block_size: Dim3 { x: dimensions[3], y: dimensions[4], z: dimensions[5] },
            cluster_size: cluster_dimensions,
            dynamic_shared_memory_size: Some(dynamic_shared_memory_size),
            module: None,
            function: None,
            workgroup_attributions: None,
            async_object: None,
            cooperative: false,
            is_async: true,
        },
        launch_block.try_into()?,
        location,
    )?)?;

    function_block.append_operation(func::r#return(&[] as &[KernelValue<'c, 't>], location)?)?;
    module.body()?.append_operation(func::func(
        format!("{kernel_name}_mosaic_gpu").as_str(),
        FuncAttributes {
            arguments: vec![pointer_type.into(), pointer_type.into()],
            llvm_emit_c_interface: true,
            ..Default::default()
        },
        function_block.try_into()?,
        location,
    )?)?;

    Ok(module)
}

/// Emit one adjustment for the entire run of equal limits before any further branching.
pub(super) fn register_limit<'c, 't>(
    context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    limit: u16,
    initial: u16,
) -> Result<(), Error> {
    if limit == initial {
        return Ok(());
    }
    let action = if limit < initial { SetMaxRegisterAction::Decrease } else { SetMaxRegisterAction::Increase };
    let action = context.nvvm_set_max_register_action_attribute(action)?;
    let count = context.integer_attribute(context.signless_integer_type(32), i64::from(limit));
    let attributes = [("regCount", count.as_ref()), ("action", action.as_ref())];
    block.append_operation(nvvm::setmaxregister(&[], &[], &attributes, false, context.unknown_location())?)?;
    Ok(())
}

impl<'c, 't> Lowering<'c, 't> {
    /// Changes each warpgroup's register budget exactly once at block entry. Adjacent groups with the same limit can
    /// execute the same instruction. An increase can block until the other groups have released their shares. There is
    /// no intervening barrier or additional adjustment.
    pub(super) fn redistribute_registers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        limits: &[u16],
    ) -> Result<(), Error> {
        let initial = limits.iter().sum::<u16>() / limits.len() as u16;
        self.register_groups(block, 0, limits, initial, 128)
    }

    /// Branches at warpgroup boundaries except for an explicit unsafe request for per-warp limits. Adjacent identical
    /// requests share an instruction even if their application labels differ.
    pub(super) fn register_groups(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        start: usize,
        limits: &[u16],
        initial: u16,
        threads: usize,
    ) -> Result<(), Error> {
        let context = self.mlir_context;
        let limit = limits[0];
        let Some(next) = limits.iter().position(|&other| other != limit) else {
            return register_limit(context, block, limit, initial);
        };
        let group = |start, limits: &[u16]| -> Result<_, Error> {
            let mut body = context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            self.register_groups(&mut body, start, limits, initial, threads)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            Ok(body.try_into()?)
        };
        let width = self.index(block, threads * (start + next))?;
        let first = append(
            block,
            arith::cmpi(self.thread, width, IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
        )?;
        block.append_operation(scf::r#if(
            first,
            &[],
            group(start, &limits[..next])?,
            Some(group(start + next, &limits[next..])?),
            self.location,
        )?)?;
        Ok(())
    }

    /// Runs the programs of a persistent worker with a deferred output store. The offset identifies the previous
    /// program's destination and the phase selects which accumulator receives the current product. Advancing the phase
    /// on every iteration lets the final drain select the previous accumulator even when the worker runs only once.
    /// A worker with no programs retains the initial offset indicating that there is nothing to store.
    pub(super) fn persistent_grid(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        first: KernelValue<'c, 't>,
        parallel_count: usize,
        stride: KernelValue<'c, 't>,
        run: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = self.location;
        let upper = self.index(block, parallel_count)?;
        let index = self.mlir_context.index_type().as_ref();
        let word = self.mlir_context.signless_integer_type(32).as_ref();
        let mut body = self.mlir_context.block(&[(index, location), (word, location), (index, location)]);
        let current = body.argument(0)?.as_ref();
        let phase = body.argument(1)?.as_ref();

        let store = self.deferred_store.as_mut().unwrap();
        let initial = [store.phase, store.offset];
        store.phase = phase;
        store.offset = body.argument(2)?.as_ref();
        run(self, &mut body, current)?;

        let one = self.integer(&mut body, 32, 1)?;
        let phase = append(&mut body, arith::xori(phase, one, location)?)?;
        let store = self.deferred_store.as_mut().unwrap();
        body.append_operation(scf::r#yield(&[phase, store.offset], location)?)?;
        let result =
            block.append_operation(scf::r#for(first, upper, stride, &initial, false, body.try_into()?, location)?)?;
        store.phase = result.result(0)?.as_ref();
        store.offset = result.result(1)?.as_ref();
        Ok(())
    }

    /// Runs the programs assigned to this cluster, then those of each cluster it successfully cancels. All threads
    /// read the same response. The wait publishes the asynchronous write and the fence and barrier protect the
    /// response from reuse while another thread is reading it.
    ///
    /// ```text
    /// cluster leader  request ───────────┐                             next request
    ///                                    ▼                                  ▲
    /// all threads     current program ── wait ── query ── fence ── barrier ─┘
    /// ```
    ///
    /// In a clustered launch, the first block multicasts the response to the same address in every block of the
    /// cluster. Each block initializes and waits on its own barrier. A failed request ends the loop. Both querying
    /// the coordinates of a failed request and issuing another request after failure have undefined behavior.
    ///
    /// A single-block product pipeline moves the request into the copy issuer's branch, after its final input issue.
    /// The wait, guarded query, fence and all-thread join remain the same.
    ///
    /// A deferred store carries its destination offset through the loop and shares the claim barrier's phase.
    /// Even a failed claim forwards the current program's offset and the next phase to the final drain.
    ///
    /// # Parameters
    ///
    ///   - `block`: Launch body, outside any guard on the program index.
    ///   - `launch`: Physical dimensions of the cluster whose first block the request identifies.
    ///   - `initial`: Cluster index along `x`, or the block index for a single block.
    ///   - `storage`: Shared storage for a 16-byte response followed by an 8-byte completion barrier.
    ///   - `after_inputs`: Whether the input issuer requests work at the loop exit.
    ///   - `run`: Decodes a cluster index and runs the active programs. Only this step may skip a pair at the tail.
    pub(super) fn dynamic_grid(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        launch: Launch,
        initial: KernelValue<'c, 't>,
        storage: KernelValue<'c, 't>,
        after_inputs: bool,
        run: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = self.location;
        let address = self.shared_address(block, storage)?;
        let response = self.shared_pointer_at(block, address)?;
        let offset = self.integer(block, 64, 16)?;
        let barrier = append(block, arith::addi(address, offset, location)?)?;
        let barrier = self.shared_pointer_at(block, barrier)?;
        let one = self.integer(block, 32, 1)?;
        self.with_participants(block, Participants::FirstThread, |_, first| {
            first.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, location)?)?;
            first.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, location)?)?;
            Ok(())
        })?;

        // Each issuer fenced its barrier. All pairs, including idle ones, join the first multicast.
        if self.pair_base.is_some() {
            self.block_barrier(block)?;
            self.whole_cluster_barrier(block, self.cluster_order)?;
        } else {
            self.rendezvous(block)?;
        }

        let index = self.mlir_context.index_type().as_ref();
        let word = self.mlir_context.signless_integer_type(32).as_ref();
        let inputs: &[_] = match &self.deferred_store {
            Some(store) => &[initial, store.phase, store.offset],
            None => &[initial, self.integer(block, 32, 0)?],
        };
        let types = [index, word, index];
        let arguments = types.map(|r#type| (r#type, location));
        let arguments = &arguments[..inputs.len()];
        let mut program = self.mlir_context.block(arguments);
        let current = program.argument(0)?.as_ref();
        let phase = program.argument(1)?.as_ref();

        if after_inputs {
            self.with_input_claim(&mut program, response, barrier, |this, body| run(this, body, current))?;
        } else {
            // Each block receives 16 bytes, even though only one thread in the cluster issues the request.
            self.with_participants(&mut program, Participants::FirstThread, |lowering, first| {
                lowering.claim_grid(first, response, barrier)
            })?;

            if let Some(store) = &mut self.deferred_store {
                store.phase = phase;
                store.offset = program.argument(2)?.as_ref();
            }
            run(self, &mut program, current)?;
        }

        self.await_completion(&mut program, barrier, phase)?;

        let pointer = append(&mut program, arith::trunci(address, word, location)?)?;
        let (success, next) = self.query_grid(&mut program, launch, pointer)?;

        // The next multicast overwrites every response. Even an idle pair must finish its reads before reuse.
        self.fence_async_shared(&mut program)?;
        self.block_barrier(&mut program)?;
        if self.pair_rank.is_some() {
            if self.deferred_store.is_some() {
                // A single pair shares this rendezvous with the end of its program.
                self.cluster_barrier(&mut program, self.cluster_order)?;
            } else {
                self.whole_cluster_barrier(&mut program, self.cluster_order)?;
            }
            self.fence_async_shared_space(&mut program, SharedSpace::Cluster)?;
        }

        let phase = append(&mut program, arith::xori(phase, one, location)?)?;
        let outputs: &[_] = match &self.deferred_store {
            Some(store) => &[next, phase, store.offset],
            None => &[next, phase],
        };

        program.append_operation(scf::condition(success, outputs, location)?)?;

        let mut body = self.mlir_context.block(arguments);
        let values = body.arguments().map(|argument| Ok(argument?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        body.append_operation(scf::r#yield(&values, location)?)?;
        let result = block.append_operation(scf::r#while(
            inputs,
            &types[..inputs.len()],
            program.try_into()?,
            body.try_into()?,
            location,
        )?)?;

        if let Some(store) = &mut self.deferred_store {
            store.phase = result.result(1)?.as_ref();
            store.offset = result.result(2)?.as_ref();
        }

        self.with_participants(block, Participants::FirstThread, |_, first| {
            first.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, location)?)?;
            Ok(())
        })
    }

    /// Expects a response to a request for a grid index and requests it. In a cluster, only the first block issues the
    /// request, and the response arrives at the same address in every block. The caller selects one thread per block.
    ///
    /// # Parameters
    ///
    ///   - `response`: Pointer to the 16 shared bytes that receive the response.
    ///   - `barrier`: Pointer to the barrier that completes when the response has arrived.
    pub(super) fn claim_grid(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        response: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let bytes = self.integer(block, 32, 16)?;
        self.expect_transfer(block, barrier, bytes)?;

        let request = |block: &mut DetachedBlock<'c, 't>, attributes| {
            block.append_operation(nvvm::clusterlaunchcontrol_try_cancel(
                &[response, barrier],
                &[],
                attributes,
                false,
                location,
            )?)?;
            Ok(())
        };

        if let Some(rank) = self.pair_rank {
            // Rank zero leads its own pair. Only rank zero of the first pair can claim another cluster.
            let rank =
                if let Some(base) = self.pair_base { append(block, arith::addi(base, rank, location)?)? } else { rank };
            let zero = self.index(block, 0)?;
            let leader = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
            let multicast = [("multicast", self.mlir_context.unit_attribute().as_ref())];
            self.when(block, leader, |block| request(block, &multicast))
        } else {
            request(block, &[])
        }
    }

    /// Reads a response at a 32-bit shared address. Returns whether the request succeeded, together with the launch
    /// index of the cluster or block that it returned, which is only valid in that case.
    pub(super) fn query_grid(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        launch: Launch,
        response: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let location = self.location;

        // LLVM can speculate the coordinate intrinsic out of a conditional. Keep the test and predicated query in one
        // instruction sequence. A failed claim returns all ones, outside the signed 32-bit launch range.
        let query = concat!(
            "  .reg .b128 response;\n",
            "  .reg .pred success;\n",
            "  ld.shared.b128 response, [$1];\n",
            "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 success, response;\n",
            "  mov.b32 $0, 0xffffffff;\n",
            "  @success clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 $0, response;\n",
        );

        let word = self.mlir_context.signless_integer_type(32).as_ref();

        // Compute the same X-fast block ordinal as at launch. The checked total fits in i32. Preserve the failure
        // sentinel on every failed response, including the final drain.
        let query = if let Some([x, y, z]) = self.native_grid
            && (y > 1 || z > 1)
        {
            format!(
                "{{\n  .reg .b32 row, plane;\n{query}\
                 @success clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 row, response;\n\
                 @success clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 plane, response;\n\
                 @success mad.lo.u32 row, plane, {y}, row;\n\
                 @success mad.lo.u32 $0, row, {x}, $0;\n}}",
            )
        } else {
            format!("{{\n{query}}}")
        };

        let id = self.inline_assembly(block, &query, "=r,r,~{memory}", &[response], word)?;
        let failure = self.integer(block, 32, u32::MAX.into())?;
        let success = append(block, arith::cmpi(id, failure, IntegerComparisonPredicate::NotEqual, location)?)?;

        // The returned coordinate identifies the first block. The grid decoder takes the cluster index instead.
        let next = append(block, arith::index_castui(id, self.mlir_context.index_type(), location)?)?;
        let next = if self.pair_rank.is_some() {
            let size = self.index(block, launch.blocks_per_cluster() as usize)?;
            append(block, arith::divui(next, size, location)?)?
        } else {
            next
        };

        Ok((success, next))
    }

    /// Decodes the logical program assigned to one block or pair of blocks.
    pub(super) fn program<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
        globals: &[KernelValue<'c, 't>],
        mut remaining: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_store(StoreAction::BeginProgram);

        let location = self.location;
        if let Some((count, width)) = plan.channel_groups {
            let count = self.index(block, count)?;
            let width = self.index(block, width)?;
            let group = append(block, arith::remui(remaining, count, location)?)?;
            self.first_channel = Some(append(block, arith::muli(group, width, location)?)?);
            remaining = append(block, arith::divui(remaining, count, location)?)?;
        }

        // Usually the last parallel axis varies fastest. For a rectangular grid of independent product
        // tiles, traverse the shorter axis first to limit the number of distinct inputs in each pass.
        let store = if plan.stream.is_some() { plan.matrix.stores.keys().next().copied() } else { plan.deferred_store };
        let short_first = matches!(plan.grid_extents.as_slice(), [rows, columns] if rows < columns)
            && store.is_some_and(|load| {
                let output = plan.matrix.stores[&load].parameter();
                let mapping = kernel.definition().operation().parameters()[output].mapping();
                mapping.tiling_axes().is_some_and(|axes| axes == [Some(0), Some(1)])
            });
        let mut coordinates = vec![self.index(block, 0)?; plan.grid_extents.len()];
        for index in 0..self.grid_order.as_ref().map_or(coordinates.len(), Vec::len) {
            let axis = match &self.grid_order {
                Some(order) => order[index],
                None if short_first => index,
                None => coordinates.len() - 1 - index,
            };
            if kernel.definition().operation().grid().axes()[axis].execution() == GridExecution::Parallel {
                let extent = self.index(block, plan.grid_extents[axis])?;
                coordinates[axis] = append(block, arith::remui(remaining, extent, location)?)?;
                remaining = append(block, arith::divui(remaining, extent, location)?)?;
            }
        }

        // The launch already holds the allocations if the block runs several programs.
        let owns_products = !plan.pairs_products() && !self.products.is_allocated();
        if owns_products {
            self.allocate_products(block, &plan.matrix.placement)?;
        }

        self.grid(block, kernel, plan, globals, &mut coordinates, 0)?;

        if owns_products {
            self.release_products(block, &plan.matrix.placement)?;
        }

        Ok(())
    }
}

/// Converts an admitted scalar data type to its native storage element type.
///
/// Integer signedness is an operation property, so all integer memrefs use signless MLIR integers. Boolean storage uses
/// `i1` with one byte per element. The 8-bit floating-point formats are stored as `i8`, which keeps their bits. Every
/// other floating-point type maps to the MLIR type of the same format.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] for a data type without native storage.
pub(super) fn element_type<'c, 't>(
    mlir_context: &'c Context<'t>,
    data_type: DataType,
) -> Result<TypeRef<'c, 't>, Error> {
    Ok(match data_type {
        DataType::Boolean => mlir_context.signless_integer_type(1).as_ref(),
        DataType::I8
        | DataType::U8
        | DataType::F8E4M3FN
        | DataType::F8E5M2
        | DataType::F8E5M3FNU
        | DataType::F8E8M0FNU => mlir_context.signless_integer_type(8).as_ref(),
        DataType::I32 | DataType::U32 => mlir_context.signless_integer_type(32).as_ref(),
        DataType::I64 | DataType::U64 => mlir_context.signless_integer_type(64).as_ref(),
        DataType::F16 => mlir_context.float16_type().as_ref(),
        DataType::BF16 => mlir_context.bfloat16_type().as_ref(),
        DataType::F32 => mlir_context.float32_type().as_ref(),
        DataType::F64 => mlir_context.float64_type().as_ref(),
        _ => {
            return Err(Error::Unsupported {
                operation: "buffer",
                reason: format!("unsupported native storage data type `{data_type}`"),
            });
        }
    })
}

/// Serializes a complete module to MLIR bytecode with the pinned Mosaic source version.
///
/// The module goes through these steps before any bytes are written.
///
///   1. Verify the module.
///   2. Lower NVGPU operations to NVVM. If the module contains WGMMA instructions, also lower NVVM to LLVM.
///   3. Replace the operations with their stable serialized forms, which records the serialization version.
///   4. Verify the module again and check that the recorded version is the pinned [`MOSAIC_GPU_SERDE_VERSION`].
///
/// This changes the module in place and enables unregistered dialects in the module's context, so the module is no
/// longer useful for inspection afterwards. Callers use a fresh compilation context and retain the resulting bytecode.
///
/// # Errors
///
/// Returns an internal error that names the failed step.
pub(crate) fn serialize(module: &Module<'_, '_>) -> Result<Vec<u8>, Error> {
    if !module.verify()? {
        return Err(MlirError::internal("the Mosaic GPU source module failed verification").into());
    }

    let mlir_context = module.context();

    let mut has_wgmma = false;
    module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
        if operation.name().as_str() == Ok(WGMMA_MMA_ASYNC_OPERATION) {
            has_wgmma = true;
            return WalkResult::Interrupt;
        }
        WalkResult::Advance
    });

    // The runtime loads NVGPU and NVVM after parsing. Lower NVGPU tokens before writing bytecode. The pinned
    // deserializer restores the NVVM attributes for proxy fences, barriers, TMA and tensor memory. It cannot
    // recover WGMMA shape, layout and scale attributes, so lower WGMMA to inline PTX while they are still typed.
    let mut lowering = mlir_context.pass_manager()?;
    lowering.add_pass(builtin::create_conversion_nvgpu_to_nvvm_pass()?);

    if has_wgmma {
        lowering.add_pass(builtin::create_conversion_nvvm_to_llvm_pass()?);
    }

    if !lowering.run(&module.as_operation()?).is_success() {
        return Err(MlirError::internal("failed to lower Mosaic GPU operations before serialization").into());
    }

    mlir_context.allow_unregistered_dialects();
    let manager = mosaic_gpu_serde_pass_manager(mlir_context, true, None)?;
    if !manager.run(&module.as_operation()?).is_success() {
        return Err(MlirError::internal("failed to run the Mosaic GPU serialization pass").into());
    }

    if !module.verify()? {
        return Err(MlirError::internal("serialized Mosaic GPU module failed verification").into());
    }

    if mosaic_gpu_serde_version(module)? != Some(i64::from(MOSAIC_GPU_SERDE_VERSION)) {
        return Err(MlirError::internal("serialized Mosaic GPU module has an unexpected serde version").into());
    }

    // Version 0 encodes inherent properties as generic attributes so the runtime can parse them before loading
    // the operations' dialects.
    module
        .as_operation()?
        .bytecode_for_version(0)
        .ok_or_else(|| MlirError::internal("failed to write Mosaic GPU bytecode").into())
}

/// Attribute that gives the native slot of a buffer to the pinned Mosaic lowering. The name is part of the contract
/// with that lowering, which uses it to identify the buffer, so it must match the pinned version exactly.
const KERNEL_ARGUMENT_INDEX_ATTRIBUTE: &str = "mosaic_gpu.from_kernel_arg_idx";

/// Unit attribute that marks the original host memref cast of a buffer before native lowering. Like
/// [`KERNEL_ARGUMENT_INDEX_ATTRIBUTE`], its name must match the pinned Mosaic lowering exactly.
const ORIGINAL_KERNEL_ARGUMENT_ATTRIBUTE: &str = "mosaic_gpu.original_kernel_arg";

/// Loads the pointer at `buffers[index]` in the host function and returns it as a flat memref of the array's elements
/// in row-major order.
///
/// `index` is the native slot of the buffer. The pointer is wrapped in a rank-1 memref descriptor, whose cast to a
/// memref carries the slot as an attribute because the native lowering uses the original argument index to identify the
/// buffer.
fn kernel_argument<'c, 't>(
    mlir_context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    buffers: KernelValue<'c, 't>,
    index: usize,
    r#type: &ArrayType,
    location: UnknownLocationRef<'c, 't>,
) -> Result<KernelValue<'c, 't>, Error> {
    let pointer_type = mlir_context.llvm_pointer_type(0)?.as_ref();
    let slot = append(
        block,
        llvm::get_element_ptr(
            buffers,
            &[],
            pointer_type,
            mlir_context.dense_i32_array_attribute(&[index as i32])?.as_ref(),
            mlir_context.type_attribute(pointer_type).as_ref(),
            None,
            location,
        )?,
    )?;
    let pointer = append(block, llvm::load(slot, pointer_type, None, false, location)?)?;
    global_buffer(mlir_context, block, pointer, r#type, Some(index), location)
}

/// Wraps a global address in a flat memref. Only a pointer taken from the original host argument list has an argument
/// index. A peer address loaded from the device metadata has the same layout but no such index.
pub(super) fn global_buffer<'c, 't>(
    mlir_context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    pointer: KernelValue<'c, 't>,
    r#type: &ArrayType,
    index: Option<usize>,
    location: UnknownLocationRef<'c, 't>,
) -> Result<KernelValue<'c, 't>, Error> {
    let (memref, count) = memref_type(mlir_context, r#type, false)?;
    let pointer_type = mlir_context.llvm_pointer_type(0)?.as_ref();
    let i64_type = mlir_context.signless_integer_type(64);

    // The flat memref has one size and a unit stride. Both pointers refer to the start of the allocation.
    let array_type = mlir_context.llvm_array_type(i64_type, 1)?.as_ref();
    let descriptor_type = mlir_context
        .llvm_literal_struct_type(&[pointer_type, pointer_type, i64_type.as_ref(), array_type, array_type], false)?
        .as_ref();

    let insert = |block: &mut DetachedBlock<'c, 't>, descriptor, value, position: &[i64]| {
        let position = mlir_context.dense_i64_array_attribute(position)?.as_ref();
        append(block, llvm::insert_value(descriptor, value, descriptor_type, position, location)?)
    };

    let i64_constant = |block: &mut DetachedBlock<'c, 't>, value: usize| {
        append(block, llvm::constant(mlir_context.integer_attribute(i64_type, value as i64), i64_type, location)?)
    };

    let mut descriptor = append(block, llvm::undef(descriptor_type, location)?)?;
    descriptor = insert(block, descriptor, pointer, &[0])?;
    descriptor = insert(block, descriptor, pointer, &[1])?;
    let offset = i64_constant(block, 0)?;
    descriptor = insert(block, descriptor, offset, &[2])?;
    let size = i64_constant(block, count)?;
    descriptor = insert(block, descriptor, size, &[3, 0])?;
    let stride = i64_constant(block, 1)?;
    descriptor = insert(block, descriptor, stride, &[4, 0])?;

    let mut cast = builtin::unrealized_conversion_cast(&[descriptor], &[memref], location)?;
    if let Some(index) = index {
        let i32_type = mlir_context.signless_integer_type(32);
        cast.set_attribute(KERNEL_ARGUMENT_INDEX_ATTRIBUTE, mlir_context.integer_attribute(i32_type, index as i64));
        cast.set_attribute(ORIGINAL_KERNEL_ARGUMENT_ATTRIBUTE, mlir_context.unit_attribute());
    }

    append(block, cast)
}

/// Initializes one CUDA tensor map per entry of `sources` on the host and returns their addresses in the launch block,
/// in the same order. Without sources it emits nothing.
///
/// The runtime accepts a single LLVM array argument by value, so the launch captures one aligned array and addresses
/// each descriptor at its original offset (i.e., [`TMA_DESCRIPTOR_BYTES`] times its position). [`TmaWindow`] describes
/// the tensor map of each window.
///
/// # Parameters
///
///   - `mlir_context`: Context that owns the module.
///   - `block`: Block of the host function, which receives the initialization.
///   - `launch`: Block of the device body, which receives the address calculations.
///   - `buffers`: Native array of buffer pointers.
///   - `buffer_layout`: Slot and type of each buffer.
///   - `sources`: Pairs of an index into `buffer_layout` and a window.
///   - `location`: Source location of the generated operations.
fn tma_descriptors<'c, 't>(
    mlir_context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    launch: &mut DetachedBlock<'c, 't>,
    buffers: KernelValue<'c, 't>,
    buffer_layout: &[(usize, ArrayType)],
    sources: &[(usize, TmaWindow)],
    location: UnknownLocationRef<'c, 't>,
) -> Result<Vec<KernelValue<'c, 't>>, Error> {
    if sources.is_empty() {
        return Ok(Vec::new());
    }

    let pointer_type = mlir_context.llvm_pointer_type(0)?.as_ref();
    let integer_type = mlir_context.signless_integer_type(64);
    let byte = mlir_context.signless_integer_type(8).as_ref();
    let storage_type = mlir_context.llvm_array_type(byte, (TMA_DESCRIPTOR_BYTES * sources.len()) as u64)?.as_ref();

    let constant = |block: &mut DetachedBlock<'c, 't>, value: usize| {
        append(
            block,
            llvm::constant(mlir_context.integer_attribute(integer_type, value as i64), integer_type, location)?,
        )
    };

    let address = |block: &mut DetachedBlock<'c, 't>, base, element_type: TypeRef<'c, 't>, index: usize| {
        append(
            block,
            llvm::get_element_ptr(
                base,
                &[],
                pointer_type,
                mlir_context.dense_i32_array_attribute(&[index as i32])?.as_ref(),
                mlir_context.type_attribute(element_type).as_ref(),
                None,
                location,
            )?,
        )
    };

    let one = constant(block, 1)?;
    let storage = append(block, llvm::alloca(one, storage_type, pointer_type, Some(64), false, location)?)?;
    for (index, &(source, matrix)) in sources.iter().enumerate() {
        let (slot, r#type) = buffer_layout
            .get(source)
            .ok_or_else(|| Error::Invalid { message: "the TMA source buffer index is out of bounds".to_owned() })?;
        let shape = r#type.static_shape().unwrap();
        let shape = shape.dimensions();
        let descriptor = address(block, storage, byte, TMA_DESCRIPTOR_BYTES * index)?;

        let source_slot = address(block, buffers, pointer_type, *slot)?;
        let source_pointer = append(block, llvm::load(source_slot, pointer_type, None, false, location)?)?;

        // The host initializer converts element strides to byte strides.
        let mut vector = |values: &[usize]| -> Result<_, Error> {
            let count = constant(block, values.len())?;
            let array = append(block, llvm::alloca(count, integer_type, pointer_type, Some(8), false, location)?)?;
            for (axis, &value) in values.iter().enumerate() {
                let value = constant(block, value)?;
                let pointer = address(block, array, integer_type.as_ref(), axis)?;
                block.append_operation(llvm::store(value, pointer, None, false, location)?)?;
            }
            Ok(array)
        };

        let (rank, sizes, strides, window, swizzle) = match matrix {
            TmaWindow::Gather(width) => (2, vector(shape)?, vector(&[shape[1], 1])?, vector(&[1, width])?, 16),
            TmaWindow::Whole | TmaWindow::Image(_) => {
                if matrix == TmaWindow::Whole {
                    validate_tma_type(r#type)?;
                }
                let sizes = vector(shape)?;
                let strides = (0..shape.len()).map(|axis| shape[axis + 1..].iter().product()).collect::<Vec<_>>();
                (shape.len(), sizes, vector(&strides)?, sizes, 16)
            }
            TmaWindow::Rows([rows, columns]) => {
                // A tensor map can transfer at most 256 elements along one axis. Adjacent groups still
                // occupy consecutive columns in the dense shared tile.
                let group = columns.min(256);
                let pitch = shape[1];
                let sizes = vector(&[shape[0], pitch / group, group])?;
                let strides = vector(&[pitch, group, 1])?;
                let window = vector(&[rows, columns / group, group])?;
                (3, sizes, strides, window, 16)
            }
            TmaWindow::Swizzled([rows, columns]) => {
                // Visit all selected rows before moving to the next group. Each row of a group spans one swizzle.
                let group = panel_columns(r#type.data_type(), columns);
                let pitch = shape[1];
                let sizes = vector(&[pitch / group, shape[0], group])?;
                let strides = vector(&[group, pitch, 1])?;
                let window = vector(&[columns / group, rows, group])?;
                (3, sizes, strides, window, group * r#type.data_type().bit_width() / 8)
            }
            TmaWindow::Interleaved([rows, columns]) => {
                // Visit eight rows of every selected group before moving to the next eight rows.
                let group = panel_columns(r#type.data_type(), columns);
                let pitch = shape[1];
                let sizes = vector(&[shape[0] / 8, pitch / group, 8, group])?;
                let strides = vector(&[8 * pitch, group, pitch, 1])?;
                let window = vector(&[rows / 8, columns / group, 8, group])?;
                (4, sizes, strides, window, group * r#type.data_type().bit_width() / 8)
            }
            TmaWindow::PackedRows { rows, members, channels } => {
                // Each transfer writes one 128-byte panel of every selected logical row. Splitting the pitch keeps the
                // jump between physical rows independent of the number of members in the window.
                let pitch = shape[1];
                let sizes = vector(&[shape[0], pitch / channels, channels])?;
                let strides = vector(&[pitch, channels, 1])?;
                let window = vector(&[rows, members, swizzle_columns(r#type.data_type())])?;
                (3, sizes, strides, window, 128)
            }
            TmaWindow::Folded { shape: [rows, columns], members, channels } => {
                // The transfer spans all members and physical rows of one panel before the next panel.
                let group = swizzle_columns(r#type.data_type());
                let pitch = shape[1];
                let sizes = vector(&[channels / group, shape[0], pitch / channels, group])?;
                let strides = vector(&[group, pitch, channels, 1])?;
                let window = vector(&[columns / group, rows / members, members, group])?;
                (4, sizes, strides, window, 128)
            }
        };

        let count = constant(block, rank)?;

        // The runtime transports 8-bit elements and 64-bit floats as unsigned integers of the same width.
        let element = constant(
            block,
            match r#type.data_type() {
                data_type if data_type.bit_width() == 8 => 1,
                DataType::U32 => 3,
                DataType::U64 | DataType::F64 => 4,
                DataType::F16 => 5,
                DataType::F32 => 6,
                DataType::BF16 => 7,
                DataType::I32 => 9,
                DataType::I64 => 10,
                _ => unreachable!(),
            },
        )?;

        // The initializer maps 16 to CU_TENSOR_MAP_SWIZZLE_NONE.
        let swizzle = constant(block, swizzle)?;
        let mut arguments = vec![descriptor, source_pointer, element, count, sizes, strides, swizzle];
        let initializer = if let TmaWindow::Image([pixels, channels]) = matrix {
            // The image indices already include the filter offsets. The bounding box covers the whole image.
            let word = mlir_context.signless_integer_type(32);
            let mut spatial = |value| -> Result<_, Error> {
                let length = constant(block, rank - 2)?;
                let array = append(block, llvm::alloca(length, word, pointer_type, Some(4), false, location)?)?;
                let scalar = append(block, arith::constant(mlir_context.integer_attribute(word, value), location)?)?;
                for axis in 0..rank - 2 {
                    let pointer = address(block, array, word.as_ref(), axis)?;
                    block.append_operation(llvm::store(scalar, pointer, None, false, location)?)?;
                }
                Ok(array)
            };
            let corner = spatial(0)?;
            let step = spatial(1)?;
            arguments.extend([corner, corner, constant(block, channels)?, constant(block, pixels)?, step]);
            "mosaic_gpu_init_tma_im2col_desc"
        } else {
            arguments.push(window);
            "mosaic_gpu_init_tma_desc"
        };
        block.append_operation(func::call(
            initializer,
            CallProperties { arguments: arguments.into_iter().map(Into::into).collect(), ..Default::default() },
            location,
        )?)?;
    }

    let maps = append(block, llvm::load(storage, storage_type, Some(64), false, location)?)?;
    let base = append(launch, builtin::unrealized_conversion_cast(&[maps], &[pointer_type], location)?)?;

    (0..sources.len()).map(|index| address(launch, base, byte, TMA_DESCRIPTOR_BYTES * index)).collect()
}

/// Declares the dynamic shared memory symbol and returns one typed view of it per planned buffer, in buffer order. Each
/// view starts at the byte offset that planning assigned. A kernel without shared buffers declares no symbol.
fn dynamic_shared_memory<'c, 't>(
    module: &Module<'c, 't>,
    block: &mut DetachedBlock<'c, 't>,
    shared_memory: &SharedMemory,
) -> Result<Vec<KernelValue<'c, 't>>, Error> {
    if shared_memory.buffers.is_empty() {
        return Ok(Vec::new());
    }

    // The pinned conversion of `gpu.dynamic_shared_memory` defines an internal symbol that consumes one static
    // byte. An external zero-length array lowers to an unsized PTX declaration with the requested base alignment.
    let mlir_context = module.context();
    let location = mlir_context.unknown_location();
    let byte = mlir_context.signless_integer_type(8);
    let space = mlir_context.integer_attribute(mlir_context.signless_integer_type(64), 3);
    let storage = mlir_context.mem_ref_type(byte, &[Size::Static(0)], None, Some(space.as_ref()), location)?;
    module.body()?.append_operation(memref::global(
        "dynamic_smem",
        SymbolVisibility::Public,
        storage,
        None,
        false,
        Some(shared_memory.alignment as i64),
        location,
    )?)?;

    let base = append(block, memref::get_global("dynamic_smem", storage, location)?)?;

    let index = mlir_context.index_type();
    let mut shared = Vec::with_capacity(shared_memory.buffers.len());
    for ((r#type, _), &offset) in shared_memory.buffers.iter().zip(&shared_memory.offsets) {
        let (view, _) = memref_type(mlir_context, r#type, true)?;
        let shift = mlir_context.integer_attribute(index, offset as i64);
        let shift = append(block, arith::constant(shift, location)?)?;
        shared.push(append(block, memref::view(base, shift, &[], view, location)?)?);
    }

    Ok(shared)
}

/// Returns the flat memref type that stores an array and its element count, which is one for a rank-0 array. Shared
/// storage uses CUDA address space `3`. Returns the error of [`validate_array`] if the array has no dense native
/// layout.
pub(super) fn memref_type<'c, 't>(
    mlir_context: &'c Context<'t>,
    r#type: &ArrayType,
    shared: bool,
) -> Result<(TypeRef<'c, 't>, usize), Error> {
    let count = validate_array(r#type)?;
    let memory_space =
        shared.then(|| mlir_context.integer_attribute(mlir_context.signless_integer_type(64), 3).as_ref());
    let memref = mlir_context.mem_ref_type(
        element_type(mlir_context, r#type.data_type())?,
        &[Size::Static(count)],
        None,
        memory_space,
        mlir_context.unknown_location(),
    )?;
    Ok((memref.as_ref(), count))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{InstructionId, Layout, StridedLayout, TiledLayout, ValueId};
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition,
        KernelParameter, KernelParameterAccess, KernelSchedule, KernelSetting,
    };
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::dialects::nvgpu;
    use ryft_mlir::dialects::nvvm::SetMaxRegisterActionAttributeRef;
    use ryft_mlir::{BlockArgumentRef, Region};

    use crate::kernels::gpu::lowering::pipeline::MatrixCopy;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, deserialize, evaluate, integer_constant, lowering, producer,
    };
    use crate::kernels::gpu::lowering::{Buffer, DeferredStore, Reference, Storage, module};
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::synchronization::StoreSynchronization;
    use crate::kernels::gpu::tests::{copy_definition, named_operations, operations};
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES, Options};

    use super::*;

    /// Isolates dynamic grid scheduling from the operations of each program.
    fn dynamic_grid_definition(programs: usize) -> KernelDefinition {
        let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
        KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap()
    }

    #[test]
    fn test_build() {
        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let module = build(
            &mlir_context,
            &target,
            Launch::new(64).unwrap(),
            "mixed_buffers",
            &[(0, ArrayType::scalar(DataType::I32)), (2, ArrayType::new_static(DataType::F32, [2, 3]))],
            &SharedMemory::new(vec![(ArrayType::new_static(DataType::F32, [2, 3]), 16)], DEFAULT_SHARED_MEMORY_BYTES)
                .unwrap(),
            &[],
            [2, 1, 1],
            |block, globals, shared, _descriptors| {
                assert_eq!(globals.len(), 2);
                assert_eq!(globals[0].r#type()?.to_string(), "memref<1xi32>");
                assert_eq!(globals[1].r#type()?.to_string(), "memref<6xf32>");
                assert_eq!(shared.len(), 1);
                assert_eq!(shared[0].r#type()?.to_string(), "memref<6xf32, 3>");
                assert_eq!(block.arguments().count(), 12);
                block.append_operation(gpu::barrier(None, mlir_context.unknown_location())?)?;
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        let operation = module.as_operation().unwrap();
        assert_eq!(operation.attribute("mosaic_gpu.arch_major").unwrap().unwrap().to_string(), "12 : i32");
        assert_eq!(operation.attribute("mosaic_gpu.arch_minor").unwrap().unwrap().to_string(), "1 : i32");

        let mut slots = Vec::new();
        let mut pointers = Vec::new();
        for operation in operations(&module) {
            if let Some(slot) = operation.attribute(KERNEL_ARGUMENT_INDEX_ATTRIBUTE).unwrap() {
                slots.push(slot.to_string());
            }
            if operation.name().as_str() == Ok("llvm.getelementptr") {
                pointers.push(operation.attribute("rawConstantIndices").unwrap().unwrap().to_string());
            }
        }
        assert_eq!(slots, vec!["0 : i32", "2 : i32"]);
        assert_eq!(pointers, vec!["array<i32: 0>", "array<i32: 2>"]);
    }

    #[test]
    fn test_build_dynamic_shared_memory() {
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(225 * 1024).unwrap();
        for (buffers, bytes) in [
            (vec![], 0),
            (vec![(ArrayType::scalar(DataType::F32), 16)], 4),
            (vec![(ArrayType::new_static(DataType::F32, [57_600]), 16)], 225 * 1024),
        ] {
            let module = build(
                &mlir_context,
                &target,
                Launch::new(32).unwrap(),
                "shared_tile",
                &[],
                &SharedMemory::new(buffers, target.maximum_shared_memory_bytes()).unwrap(),
                &[],
                [1, 1, 1],
                |_, _, _, _| Ok(()),
            )
            .unwrap();

            let restored_context = Context::new();
            let restored = deserialize(&restored_context, &serialize(&module).unwrap());
            let [launch] = named_operations(&restored, "gpu.launch");
            assert_eq!(integer_constant(launch.operand_value(7).unwrap()), bytes);
            let allocations = operations(&restored)
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("memref.global"))
                .count();
            assert_eq!(allocations, usize::from(bytes != 0));
        }
    }

    #[test]
    fn test_build_dynamic_shared_memory_alignment() {
        // The 256-byte aligned transport comes first in memory, followed by the tile and then the barrier.
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(49_432).unwrap();
        let storage = vec![
            (ArrayType::scalar(DataType::U64), 16),
            (ArrayType::new_static(DataType::F32, [12_289]), 128),
            (ArrayType::new_static(DataType::F16, [128]), 256),
        ];
        let module = build(
            &mlir_context,
            &target,
            Launch::new(32).unwrap(),
            "aligned_tiles",
            &[],
            &SharedMemory::new(storage, target.maximum_shared_memory_bytes()).unwrap(),
            &[],
            [1, 1, 1],
            |_, _, shared, _| {
                let mut shifts = Vec::new();
                for value in shared {
                    let view = producer(*value);
                    assert_eq!(view.name().as_str(), Ok("memref.view"));
                    shifts.push(integer_constant(view.operand_value(1).unwrap()));
                }
                assert_eq!(shifts, [49_424, 256, 0]);
                Ok(())
            },
        )
        .unwrap();

        let restored_context = Context::new();
        let restored = deserialize(&restored_context, &serialize(&module).unwrap());
        let [launch] = named_operations(&restored, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(7).unwrap()), 49_432);
        let [storage] = named_operations(&restored, "memref.global");
        assert!(!storage.has_attribute("initial_value"));
        assert_eq!(storage.integer_attribute("alignment").unwrap().signless_value(), 256);
        let [_, _, _] = named_operations(&restored, "memref.view");
    }

    #[test]
    fn test_build_cluster() {
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let dimensions = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
        let module = build(
            &mlir_context,
            &target,
            dimensions,
            "clustered",
            &[],
            &SharedMemory::new(vec![(ArrayType::scalar(DataType::F32), 16)], DEFAULT_SHARED_MEMORY_BYTES).unwrap(),
            &[],
            [4, 1, 1],
            |block, globals, shared, _| {
                assert_eq!(globals.len(), 0);
                assert_eq!(block.arguments().count(), 18);
                assert_eq!(shared.len(), 1);
                assert_eq!(block.argument(12)?.r#type()?.to_string(), "index");
                assert_eq!(block.argument(15)?.r#type()?.to_string(), "index");
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        let [launch] = named_operations(&module, "gpu.launch");
        let segments = launch.attribute("operandSegmentSizes").unwrap().unwrap();
        assert_eq!(segments.to_string(), "array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>");

        // Four blocks form two complete pairs but leave the last pair of a six-block cluster missing.
        let result = build(
            &mlir_context,
            &target,
            dimensions.with_blocks_per_cluster(6).unwrap(),
            "invalid_cluster",
            &[],
            &SharedMemory::default(),
            &[],
            [4, 1, 1],
            |_, _, _, _| panic!("invalid launch must be rejected before body construction"),
        );
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "physical grid must be divisible by the cluster dimensions",
        ));
    }

    #[test]
    fn test_build_rejects_invalid_grid() {
        let mlir_context = Context::new();
        let result = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "empty",
            &[],
            &SharedMemory::default(),
            &[],
            [0, 1, 1],
            |_, _, _, _| panic!("invalid launch must be rejected before body construction"),
        );
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "buffer layout or launch grid exceeds native ABI limits",
        ));
    }

    #[test]
    fn test_build_rejects_invalid_buffer_slot() {
        let mlir_context = Context::new();
        let result = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "invalid_slot",
            &[(i32::MAX as usize + 1, ArrayType::scalar(DataType::I32))],
            &SharedMemory::default(),
            &[],
            [1, 1, 1],
            |_, _, _, _| panic!("invalid launch must be rejected before body construction"),
        );
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "buffer layout or launch grid exceeds native ABI limits",
        ));
    }

    #[test]
    fn test_lowering_redistribute_registers() {
        let definition = copy_definition(ArrayType::new_static(DataType::F32, [256]));
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let schedule = KernelSchedule::new();
        let target = Target::new(9, 0).unwrap();
        let mut keys = Vec::new();
        for limits in [[192, 64], [64, 192]] {
            // SAFETY: The test inspects the emitted operations without launching the kernel.
            let choice = unsafe { Schedule::ordinary(&work).with_register_limits(limits) }.unwrap();
            let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(
                report.settings()["unverified_register_limits"],
                KernelSetting::Applied(format!("128 per thread, then {limits:?}")),
            );
            keys.push(Compiler.code_generation_key(&target, &options, &report).unwrap());

            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [first, second] = named_operations(&module, "nvvm.setmaxregister");
            let branch = first.parent_operation().unwrap().unwrap();
            assert_eq!(second.parent_operation().unwrap().unwrap(), branch);
            assert_ne!(first.parent_block().unwrap(), second.parent_block().unwrap());
            let split = producer(branch.operand_value(0).unwrap());
            assert_eq!(
                split.integer_attribute("predicate").unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            assert_eq!(integer_constant(split.operand_value(1).unwrap()), 128);
            for (operation, limit) in [first, second].into_iter().zip(limits) {
                let action = operation.attribute("action").unwrap().unwrap();
                let action = action.cast::<SetMaxRegisterActionAttributeRef>().unwrap();
                assert_eq!(action.value().unwrap().as_str(), if limit < 128 { "decrease" } else { "increase" });
                assert_eq!(operation.integer_attribute("regCount").unwrap().signless_value(), i64::from(limit));
            }
            assert_serializes(&module);
        }
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn test_lowering_persistent_grid() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let word = context.signless_integer_type(32).as_ref();
        let mut block = context.block(&[(index, location), (index, location), (word, location), (index, location)]);
        let [worker, stride, phase, empty] = [0, 1, 2, 3].map(|i| block.argument(i).unwrap().as_ref());

        let array = ArrayType::new_static(DataType::BF16, [128, 64]);
        let parameter = KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let entry = definition.body().entry_region_ref();
        let owner = ValueId::new(entry.id(), entry.input_ids()[0]);
        let mut lowering = lowering(&context, worker, stride);
        lowering.deferred_store = Some(DeferredStore {
            owner,
            slab: MatrixCopy::entry(&definition.verify().unwrap(), owner).unwrap(),
            slots: empty,
            destination: Reference {
                static_transform: None,
                predicate: None,
                buffer: Buffer { owner, storage: Storage::Global(empty), r#type: array },
                shape: vec![128, 64],
                offset: empty,
                strides: vec![64, 1],
                valid_extents: vec![empty; 2],
            },
            empty,
            offset: empty,
            phase,
            synchronization: StoreSynchronization::new(InstructionId::new(entry.id(), 0), false),
        });

        // Each program sees the phase and offset of its iteration and leaves the offset of its own output behind.
        let mut state = None;
        lowering
            .persistent_grid(&mut block, worker, 7, stride, |lowering, _, program| {
                let store = lowering.deferred_store.as_mut().unwrap();
                state = Some([program, store.phase, store.offset]);
                store.offset = program;
                Ok(())
            })
            .unwrap();
        let programs = block.operations().unwrap().last().unwrap().unwrap();
        assert_eq!(programs.name().as_str(), Ok("scf.for"));
        let body = programs.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let arguments = [0, 1, 2].map(|i| body.argument(i).unwrap().as_ref());
        assert_eq!(state, Some(arguments));

        // A worker without programs returns the initial state, whose offset says that there is nothing to store.
        assert_eq!(programs.operand_value(0).unwrap(), worker);
        assert_eq!(integer_constant(programs.operand_value(1).unwrap()), 7);
        assert_eq!([2, 3, 4].map(|i| programs.operand_value(i).unwrap()), [stride, phase, empty]);

        // Every program passes on the other phase and its own offset, so one program already flips the phase.
        let next = body.operations().unwrap().last().unwrap().unwrap();
        assert_eq!(next.name().as_str(), Ok("scf.yield"));
        for phase in [0, 1] {
            assert_eq!(evaluate(next.operand_value(0).unwrap(), vec![(arguments[1], phase)]), 1 - phase);
        }
        assert_eq!(next.operand_value(1).unwrap(), arguments[0]);

        // The final drain uses the state after the last program.
        let store = lowering.deferred_store.as_ref().unwrap();
        assert_eq!([store.phase, store.offset], [0, 1].map(|i| programs.result(i).unwrap().as_ref()));
    }

    #[test]
    fn test_native_grid() {
        let definition = dynamic_grid_definition(12);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let order = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        for width in [1, 2] {
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(width).unwrap();
            let options = Options::default().with_launch(launch).with_loop_schedule(order.clone());
            assert_eq!(options.native_grid(), None);
            let x = 2 * width as usize;
            let grid = [x, 3, 2];
            let options = options.with_native_grid(grid);
            assert_eq!(options.native_grid(), Some(grid));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["native_grid"], KernelSetting::Applied(format!("{grid:?}")));
            let other = options.clone().with_native_grid([x, 2, 3]);
            let alt = Compiler.report(&kernel, &target, &other, &schedule);
            assert_ne!(
                Compiler.code_generation_key(&target, &options, &report).unwrap(),
                Compiler.code_generation_key(&target, &other, &alt).unwrap()
            );

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let program = operations(&module).into_iter().find(|op| op.name().as_str() == Ok("scf.while")).unwrap();
            let first = program.operand_value(0).unwrap();
            let base = if width == 2 { 12 } else { 0 };
            let [a, b, c] = [base, base + 1, base + 2].map(|i| body.argument(i).unwrap().as_ref());
            for n in 0..12 {
                assert_eq!(evaluate(first, vec![(a, n % 2), (b, n / 2 % 3), (c, n / 6)]), n);
            }
            let [query] = named_operations(&module, "llvm.inline_asm");
            let assembly = query.string_attribute("asm_string").unwrap().string().to_string();
            for axis in ["x", "y", "z"] {
                assert!(
                    assembly.contains(&format!("@success clusterlaunchcontrol.query_cancel.get_first_ctaid::{axis}"))
                );
            }
            assert!(assembly.contains("@success mad.lo.u32 row, plane, 3, row;"));
            assert!(assembly.contains(&format!("@success mad.lo.u32 $0, row, {x}, $0;")));
            assert_serializes(&module);
        }

        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch);
        for grid in [[3, 8, 1], [4, 3, 1], [0, 3, 2], [2, 65536, 1], [2, 1, 65536], [usize::MAX, 2, 2]] {
            let options = options.clone().with_native_grid(grid);
            assert!(matches!(
                Compiler.module(&context, &kernel, &target, &options, &schedule),
                Err(Error::Invalid { message }) if message.starts_with("native grid")
            ));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert!(matches!(report.settings()["native_grid"], KernelSetting::Rejected { .. }));
        }
    }

    #[test]
    fn test_grid_order() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3), GridAxis::parallel(4)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let options = Options::default().with_native_grid([2, 4, 1]);
        assert_eq!(options.grid_order(), None);
        let mut keys = Vec::new();
        for order in [[0, 2], [2, 0]] {
            let options = options.clone().with_grid_order(order);
            assert_eq!(options.grid_order(), Some(order.as_slice()));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["grid_order"], KernelSetting::Applied(format!("{order:?}")));
            keys.push(Compiler.code_generation_key(&target, &options, &report).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [a, b] = named_operations(&module, "arith.remui");
            let extents = [a, b].map(|op| integer_constant(op.operand_value(1).unwrap()));
            assert_eq!(extents, if order[0] == 0 { [2, 4] } else { [4, 2] });
            let [steps] = named_operations(&module, "scf.for");
            assert_eq!(integer_constant(steps.operand_value(1).unwrap()), 3);
            assert_serializes(&module);
        }
        assert_ne!(keys[0], keys[1]);
        for invalid in [vec![2], vec![0, 0], vec![0, 1], vec![2, 3], vec![0, 1, 2]] {
            let options = options.clone().with_grid_order(invalid);
            assert!(matches!(
                Plan::new(&kernel, &target, &options, &schedule),
                Err(Error::Invalid { message }) if message.contains("each parallel axis")
            ));
        }
    }

    #[test]
    fn test_lowering_dynamic_grid() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3), GridAxis::parallel(4)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let choice = Schedule::ordinary(&work).with_dynamic_grid().unwrap();
        let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::MIN);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.settings()["persistent_workers"], KernelSetting::Ignored("1".into()));
        assert_eq!(
            report.settings()["dynamic_grid"],
            KernelSetting::Applied("response at byte 0, completion barrier at byte 16".into()),
        );

        let context = Context::new();
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap();
        let bytes = lowered.shared_memory_bytes();
        let module = lowered.into_module();
        assert_eq!(bytes, 24);
        let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
        assert!(request.attribute("multicast").unwrap().is_none());
        let [] = named_operations(&module, "nvvm.cluster.wait");
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        let [wait] = named_operations(&module, "nvvm.mbarrier.try_wait.parity");
        assert_eq!(request.operand_value(1).unwrap(), charge.operand_value(0).unwrap());
        assert_eq!(request.operand_value(1).unwrap(), wait.operand_value(0).unwrap());
        assert_eq!(integer_constant(charge.operand_value(1).unwrap()), 16);

        // Failure must neither extract an undefined coordinate nor start another request.
        let [query] = named_operations(&module, "llvm.inline_asm");
        let assembly = query.string_attribute("asm_string").unwrap().string().to_string();
        assert!(assembly.contains("@success clusterlaunchcontrol.query_cancel.get_first_ctaid::x"));
        let [condition] = named_operations(&module, "scf.condition");
        let success = producer(condition.operand_value(0).unwrap());
        assert_eq!(success.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(producer(success.operand_value(0).unwrap()), query);
        let next = producer(condition.operand_value(1).unwrap());
        assert_eq!(producer(next.operand_value(0).unwrap()), query);
        let [steps] = named_operations(&module, "scf.for");
        assert_eq!(integer_constant(steps.operand_value(1).unwrap()), 3);
        assert_serializes(&module);

        for (unsupported, expected) in [
            (Target::new(9, 0).unwrap(), "a dynamic grid requires compute capability 10.0 or later"),
            (target.clone().with_ptx_version(8, 5), "a dynamic grid requires PTX 8.6 or later"),
        ] {
            assert!(matches!(
                Plan::new(&kernel, &unsupported, &options, &schedule),
                Err(Error::Invalid { message }) if message == expected,
            ));
        }
        let schedule = schedule.with_maximum_scratch_bytes(23);
        assert!(matches!(Plan::new(&kernel, &target, &options, &schedule), Err(Error::SharedMemory { .. })));

        let empty = dynamic_grid_definition(0);
        let kernel = empty.verify().unwrap();
        let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule),
            Err(Error::Invalid { message }) if message == "a dynamic grid requires at least one parallel program",
        ));
    }

    #[test]
    fn test_lowering_dynamic_grid_cluster() {
        let definition = dynamic_grid_definition(7);
        let kernel = definition.verify().unwrap();
        let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch).with_loop_schedule(LoopSchedule::Explicit(choice));
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &Target::new(10, 0).unwrap(), &options, &schedule).unwrap();

        // Every block charges its local barrier. Only the first thread in the first block issues the request.
        let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
        assert!(request.attribute("multicast").unwrap().is_some());
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        let leader = request.parent_operation().unwrap().unwrap();
        assert_eq!(leader.parent_operation().unwrap(), charge.parent_operation().unwrap());
        let first = producer(charge.parent_operation().unwrap().unwrap().operand_value(0).unwrap());
        assert_eq!(first.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
        assert_eq!(integer_constant(first.operand_value(1).unwrap()), 1);
        let rank = producer(leader.operand_value(0).unwrap());
        assert_eq!(producer(rank.operand_value(0).unwrap()).name().as_str(), Ok("arith.remui"));
        assert_eq!(integer_constant(rank.operand_value(1).unwrap()), 0);
        let [wait] = named_operations(&module, "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta");
        assert_eq!(request.operand_value(1).unwrap(), wait.operand_value(0).unwrap());
        assert_eq!(charge.operand_value(0).unwrap(), wait.operand_value(0).unwrap());

        // Both the initial launch and a successful claim feed a cluster index to the grid decoder.
        let [program, _] = named_operations(&module, "scf.while");
        assert_eq!(program.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 12);
        let [_, condition] = named_operations(&module, "scf.condition");
        let next = producer(condition.operand_value(1).unwrap());
        assert_eq!(next.name().as_str(), Ok("arith.divui"));
        assert_eq!(integer_constant(next.operand_value(1).unwrap()), 2);
        let [query] = named_operations(&module, "llvm.inline_asm");
        let cast = producer(next.operand_value(0).unwrap());
        assert_eq!(producer(cast.operand_value(0).unwrap()), query);

        // Both barriers must be visible before the first multicast, and all readers must finish before reuse.
        let [publish] = named_operations(&module, "nvvm.fence.mbarrier.init");
        let [release, acquire] = named_operations(&module, "nvvm.fence.proxy");
        let [start, _, finish] = named_operations(&module, "nvvm.cluster.arrive.relaxed");
        let [setup, _, reuse] = named_operations(&module, "nvvm.cluster.wait");
        let mut sequence = operations(&module).into_iter();
        for event in [publish, start, setup, charge, request, wait, query, release, finish, reuse, acquire, condition] {
            assert!(sequence.any(|operation| operation == event));
        }
        assert_serializes(&module);

        for supported in [
            Target::new(10, 3).unwrap().with_ptx_version(8, 8),
            Target::new(10, 7).unwrap().with_ptx_version(9, 4),
            Target::new(11, 0).unwrap().with_ptx_version(9, 0),
            Target::new(12, 1).unwrap().with_ptx_version(8, 8),
        ] {
            Compiler.admit(&kernel, &supported, &options, &schedule).unwrap();
        }
        for (unsupported, expected) in [
            (Target::new(10, 3).unwrap().with_ptx_version(8, 7), "on this target requires PTX 8.8 or later"),
            (Target::new(10, 7).unwrap().with_ptx_version(9, 3), "on this target requires PTX 9.4 or later"),
            (Target::new(11, 0).unwrap().with_ptx_version(8, 8), "on this target requires PTX 9.0 or later"),
            (Target::new(12, 1).unwrap().with_ptx_version(8, 7), "on this target requires PTX 8.8 or later"),
            (Target::new(12, 9).unwrap(), "requires cluster launch control multicast"),
        ] {
            assert!(matches!(
                Compiler.module(&context, &kernel, &unsupported, &options, &schedule),
                Err(Error::Invalid { message }) if message == format!("a clustered dynamic grid {expected}"),
            ));
        }
    }

    #[test]
    fn test_lowering_dynamic_grid_cluster_tail() {
        let definition = dynamic_grid_definition(7);
        let kernel = definition.verify().unwrap();
        let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(6).unwrap();
        let options = Options::default().with_launch(launch).with_loop_schedule(choice);
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Seven programs need three clusters of three pairs. The final cluster has two idle pairs.
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 18);
        assert_eq!(integer_constant(launch.operand_value(7).unwrap()), 6);

        // All blocks meet after the initialization of the pair barriers, after that of the completion barrier, after
        // each program and at the end.
        let names = ["nvvm.fence.mbarrier.init", "nvvm.cluster.wait", "nvvm.clusterlaunchcontrol.try.cancel"];
        let steps = operations(&module)
            .iter()
            .filter_map(|operation| names.iter().position(|name| operation.name().as_str() == Ok(name)))
            .collect::<Vec<_>>();
        assert_eq!(steps, [0, 1, 0, 1, 2, 1, 1]);

        // The first thread of physical block zero issues the only request, even with three pair leaders.
        let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
        assert!(request.attribute("multicast").unwrap().is_some());
        let leader = request.parent_operation().unwrap().unwrap();
        let elected = producer(leader.operand_value(0).unwrap());
        let rank = producer(elected.operand_value(0).unwrap());
        assert_eq!(rank.name().as_str(), Ok("arith.addi"));
        assert_eq!(integer_constant(elected.operand_value(1).unwrap()), 0);

        // Only the program body is guarded. Every block queries the response and waits for all the readers.
        let [query] = named_operations(&module, "llvm.inline_asm");
        let body = query.parent_block().unwrap().unwrap();
        let mut steps = body.operations().unwrap().map(Result::unwrap);
        let first = leader.parent_operation().unwrap().unwrap();
        assert!(steps.any(|step| step == first));
        let guard = steps.find(|step| step.name().as_str() == Ok("scf.if")).unwrap();
        assert!(steps.any(|step| step == query));
        assert!(steps.any(|step| step.name().as_str() == Ok("nvvm.cluster.wait")));

        // The elected block and the program index must use the same pair base for every successful claim.
        let active = producer(guard.operand_value(0).unwrap());
        assert_eq!(
            active.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(integer_constant(active.operand_value(1).unwrap()), 7);
        let program = producer(active.operand_value(0).unwrap());
        let start = producer(program.operand_value(0).unwrap());
        let pair = producer(program.operand_value(1).unwrap());
        assert_eq!(start.operand_value(0).unwrap(), body.argument(0).unwrap().as_ref());
        assert_eq!(integer_constant(start.operand_value(1).unwrap()), 3);
        assert_eq!(pair.operand_value(0).unwrap(), rank.operand_value(0).unwrap());
        assert_eq!(integer_constant(pair.operand_value(1).unwrap()), 2);

        let condition = steps.last().unwrap();
        assert_eq!(condition.name().as_str(), Ok("scf.condition"));
        let next = producer(condition.operand_value(1).unwrap());
        assert_eq!(next.name().as_str(), Ok("arith.divui"));
        assert_eq!(integer_constant(next.operand_value(1).unwrap()), 6);
        assert_serializes(&module);
    }

    #[test]
    fn test_element_type() {
        let mlir_context = Context::new();
        for (data_type, expected) in [
            (DataType::Boolean, "i1"),
            (DataType::I8, "i8"),
            (DataType::U8, "i8"),
            (DataType::F8E4M3FN, "i8"),
            (DataType::F8E5M2, "i8"),
            (DataType::F8E5M3FNU, "i8"),
            (DataType::F8E8M0FNU, "i8"),
            (DataType::I32, "i32"),
            (DataType::U32, "i32"),
            (DataType::I64, "i64"),
            (DataType::U64, "i64"),
            (DataType::F16, "f16"),
            (DataType::BF16, "bf16"),
            (DataType::F32, "f32"),
            (DataType::F64, "f64"),
        ] {
            assert_eq!(element_type(&mlir_context, data_type).unwrap().to_string(), expected);
        }

        for data_type in [DataType::Token, DataType::I16, DataType::U16] {
            assert!(matches!(
                element_type(&mlir_context, data_type),
                Err(Error::Unsupported { operation: "buffer", reason })
                    if reason == format!("unsupported native storage data type `{data_type}`"),
            ));
        }
    }

    #[test]
    fn test_serialize() {
        let mlir_context = Context::new();
        let module = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "serialization",
            &[],
            &SharedMemory::new(vec![(ArrayType::new_static(DataType::F32, [4]), 16)], DEFAULT_SHARED_MEMORY_BYTES)
                .unwrap(),
            &[],
            [1, 1, 1],
            |_, _, _, _| Ok(()),
        )
        .unwrap();

        let bytes = serialize(&module).unwrap();
        assert!(bytes.starts_with(b"ML\xefR"));
        let parsed = mlir_context.parse_module_from_bytes(&bytes).unwrap();
        assert!(parsed.verify().unwrap());
        assert_eq!(parsed.as_operation().unwrap().bytecode_for_version(0).unwrap(), bytes);
        assert_eq!(parsed.to_string(), module.to_string());
    }

    #[test]
    fn test_serialize_async_tokens() {
        let mlir_context = Context::new();
        let location = mlir_context.unknown_location();
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let module = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "async_serialization",
            &[(0, r#type.clone())],
            &SharedMemory::new(vec![(r#type, 16)], DEFAULT_SHARED_MEMORY_BYTES).unwrap(),
            &[],
            [1, 1, 1],
            |block, globals, shared, _descriptors| {
                let index = append(
                    block,
                    arith::constant(mlir_context.integer_attribute(mlir_context.index_type(), 0), location)?,
                )?;
                let token = append(
                    block,
                    nvgpu::device_async_copy(shared[0], &[index], globals[0], &[index], 1, None, false, location)?,
                )?;
                let group = append(block, nvgpu::device_async_create_group(&[token], location)?)?;
                block.append_operation(nvgpu::device_async_wait(group, Some(0), location)?)?;
                Ok(())
            },
        )
        .unwrap();

        let bytes = serialize(&module).unwrap();
        let mut asynchronous_operations = Vec::new();
        for operation in operations(&module) {
            let name = operation.name().as_str().unwrap().to_owned();
            if name.starts_with("stable_mosaic_gpu.nvvm.cp.async.") {
                asynchronous_operations.push((name, operation.results().count()));
            }
        }
        assert_eq!(
            asynchronous_operations,
            vec![
                ("stable_mosaic_gpu.nvvm.cp.async.shared.global".to_owned(), 0),
                ("stable_mosaic_gpu.nvvm.cp.async.commit.group".to_owned(), 0),
                ("stable_mosaic_gpu.nvvm.cp.async.wait.group".to_owned(), 0),
            ],
        );
        deserialize(&Context::new(), &bytes);
    }

    #[test]
    fn test_tma_descriptors() {
        let mlir_context = Context::new();
        let module = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            Launch::new(32).unwrap(),
            "descriptors",
            &[
                (2, ArrayType::new_static(DataType::I64, [4])),
                (5, ArrayType::new_static(DataType::BF16, [2, 8])),
                (8, ArrayType::new_static(DataType::F32, [256, 1024])),
                (9, ArrayType::new_static(DataType::F8E4M3FN, [256, 512])),
                (10, ArrayType::new_static(DataType::F8E5M2, [256, 512])),
                (11, ArrayType::new_static(DataType::I8, [64, 128])),
                (12, ArrayType::new_static(DataType::BF16, [32768, 4096])),
            ],
            &SharedMemory::default(),
            &[
                (1, TmaWindow::Whole),
                (0, TmaWindow::Whole),
                (2, TmaWindow::Rows([16, 512])),
                (2, TmaWindow::Swizzled([64, 32])),
                (3, TmaWindow::Swizzled([64, 512])),
                (4, TmaWindow::Swizzled([128, 64])),
                (3, TmaWindow::Interleaved([64, 256])),
                (2, TmaWindow::Swizzled([64, 8])),
                (5, TmaWindow::Rows([16, 64])),
                (6, TmaWindow::PackedRows { rows: 32, members: 4, channels: 128 }),
                (6, TmaWindow::Folded { shape: [128, 64], members: 2, channels: 128 }),
                (6, TmaWindow::Folded { shape: [64, 128], members: 2, channels: 128 }),
            ],
            [1, 1, 1],
            |_, _, _, descriptors| {
                assert_eq!(descriptors.len(), 12);
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        // Three descriptors address slot 8. Dense rows keep adjacent column groups together. The swizzled layout visits
        // all rows before the next group. A half panel uses a 64-byte swizzle and a quarter panel one of 32 bytes. The
        // interleaved layout visits eight rows of all groups before the next eight rows.
        let mut stores = Vec::new();
        let mut calls = Vec::new();
        let mut capture = None;
        let maps = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 1536).unwrap();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.store" => {
                    let pointer = producer(operation.operand_value(1).unwrap());
                    let base = pointer.operand_value(0).unwrap();
                    let axis = pointer.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0).unwrap();
                    let constant = producer(operation.operand_value(0).unwrap());
                    stores.push((base, axis, constant.integer_attribute("value").unwrap().signless_value()));
                }
                "func.call" => calls.push(operation),
                "llvm.load" if operation.result_type(0).unwrap() == maps.as_ref() => {
                    assert_eq!(operation.integer_attribute("alignment").unwrap().signless_value(), 64);
                    assert!(capture.replace(operation.operand_value(0).unwrap()).is_none());
                }
                _ => {}
            }
        }

        let storage = capture.unwrap();
        assert_eq!(producer(storage).integer_attribute("alignment").unwrap().signless_value(), 64);
        let expected = [
            (5, 7, &[2, 8][..], &[8, 1][..], 16, &[2, 8][..]),
            (2, 10, &[4][..], &[1][..], 16, &[4][..]),
            (8, 6, &[256, 4, 256][..], &[1024, 256, 1][..], 16, &[16, 2, 256][..]),
            (8, 6, &[32, 256, 32][..], &[32, 1024, 1][..], 128, &[1, 64, 32][..]),
            (9, 1, &[4, 256, 128][..], &[128, 512, 1][..], 128, &[4, 64, 128][..]),
            (10, 1, &[8, 256, 64][..], &[64, 512, 1][..], 64, &[1, 128, 64][..]),
            (9, 1, &[32, 4, 8, 128][..], &[4096, 128, 512, 1][..], 128, &[8, 2, 8, 128][..]),
            (8, 6, &[128, 256, 8][..], &[8, 1024, 1][..], 32, &[1, 64, 8][..]),
            (11, 1, &[64, 2, 64][..], &[128, 64, 1][..], 16, &[16, 1, 64][..]),
            (12, 7, &[32768, 32, 128][..], &[4096, 128, 1][..], 128, &[32, 4, 64][..]),
            (12, 7, &[2, 32768, 32, 64][..], &[64, 4096, 128, 1][..], 128, &[1, 64, 2, 64][..]),
            (12, 7, &[2, 32768, 32, 64][..], &[64, 4096, 128, 1][..], 128, &[2, 32, 2, 64][..]),
        ];
        assert_eq!(calls.len(), expected.len());
        assert_eq!(stores.len(), 105);
        for (index, (slot, code, sizes, strides, bytes, tile)) in expected.into_iter().enumerate() {
            let call = calls[index];
            assert_eq!(call.attribute("callee").unwrap().unwrap().to_string(), "@mosaic_gpu_init_tma_desc");
            let arguments = call.operand_values().collect::<Result<Vec<_>, _>>().unwrap();
            let [descriptor, source, element, rank, shape, steps, swizzle, window] = arguments[..] else {
                panic!("expected eight descriptor arguments")
            };

            let address = producer(descriptor);
            assert_eq!(address.operand_value(0).unwrap(), storage);
            assert_eq!(address.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0), Ok(index * 128));

            let slot_pointer = producer(producer(source).operand_value(0).unwrap());
            assert_eq!(slot_pointer.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 1);
            assert_eq!(slot_pointer.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0), Ok(slot));
            for (argument, expected) in [(element, code), (rank, sizes.len() as i64), (swizzle, bytes)] {
                assert_eq!(producer(argument).integer_attribute("value").unwrap().signless_value(), expected);
            }

            for (pointer, expected) in [(shape, sizes), (steps, strides), (window, tile)] {
                let actual = stores
                    .iter()
                    .filter(|(base, _, _)| *base == pointer)
                    .map(|(_, axis, value)| (*axis, *value))
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected.iter().copied().enumerate().collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn test_memref_type() {
        let mlir_context = Context::new();
        let r#type = ArrayType::new_static(DataType::F32, [0, 3]);
        assert_eq!(memref_type(&mlir_context, &r#type, false).unwrap().0.to_string(), "memref<0xf32>");
        assert_eq!(memref_type(&mlir_context, &r#type, true).unwrap().0.to_string(), "memref<0xf32, 3>");

        let row_major = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let (memref, count) = memref_type(&mlir_context, &row_major, false).unwrap();
        assert_eq!(memref.to_string(), "memref<6xf32>");
        assert_eq!(count, 6);

        let strided =
            ArrayType::new_static(DataType::F32, [3]).with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert!(matches!(
            memref_type(&mlir_context, &strided, false),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "requires untiled dense row-major arrays",
        ));
    }
}
