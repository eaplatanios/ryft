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
//!   | 12 to 14        | Cluster index (`x`, `y`, `z`)                  | Two-block clusters |
//!   | 15 to 17        | Launch grid extents, in clusters               | Two-block clusters |
//!
//! The kernel body reads argument 3 as its thread index and argument 9 as the number of threads. A single block finds
//! its logical program through argument 0. A cluster uses argument 12 instead, and argument 0 modulo the cluster size
//! is the rank of the block within its cluster.
//!
//! # Serialization
//!
//! The compiler lowers NVGPU operations before serialization and leaves the launch intact. Mosaic moves the flat memref
//! descriptors into the launch before outlining, so the kernel can capture the underlying buffer pointers.

use ryft_core::{ArrayType, DataType};
use ryft_mlir::dialects::gpu::{Dim3, LaunchProperties};
use ryft_mlir::dialects::llvm::Linkage;
use ryft_mlir::dialects::mosaic::gpu::{mosaic_gpu_serde_pass_manager, mosaic_gpu_serde_version};
use ryft_mlir::dialects::{arith, builtin, func, gpu, llvm, memref, nvvm};
use ryft_mlir::{
    Attribute, Block, Context, DetachedBlock, DialectHandle, Module, Operation, Size, SymbolVisibility, Type, TypeRef,
    UnknownLocationRef, Value, WalkOrder, WalkResult,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

use crate::kernels::gpu::lowering::memory::validate_tma_type;
use crate::kernels::gpu::lowering::pipeline::panel_columns;
use crate::kernels::gpu::lowering::validation::validate_array;
use crate::kernels::gpu::lowering::{KernelValue, SharedMemory, append};
use crate::kernels::gpu::{Error, Target};

/// Size in bytes of one CUDA tensor map (i.e., one TMA descriptor) passed by value to the outlined kernel. The
/// descriptors count toward the kernel's parameter limit, which bounds how many copies a kernel can plan.
pub(super) const TMA_DESCRIPTOR_BYTES: usize = 128;

/// Shape and shared memory layout of the window that one TMA transfer moves between a global array and shared memory.
///
/// Planning selects a window for each transfer. [`build`] turns it into a tensor map on the host, and the device code
/// looks the descriptor up by the value that owns it together with its window. The two matrix variants hold the shape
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
/// The resulting tensor maps for a parameter of shape `[height, pitch]` list the slowest axis first.
///
///   | Variant    | Tensor Map Shape                 | Window                           | Swizzle         |
///   | ---------- | -------------------------------- | -------------------------------- | --------------- |
///   | `Whole`    | Parameter shape                  | Parameter shape                  | None            |
///   | `Rows`     | `[height, pitch / group, group]` | `[rows, columns / group, group]` | None            |
///   | `Swizzled` | `[pitch / group, height, group]` | `[columns / group, rows, group]` | 64 or 128 bytes |
#[derive(Copy, Clone, Eq, PartialEq, Hash)]
pub(super) enum TmaWindow {
    /// The entire dense parameter in its original shape. Explicit asynchronous copies use it, as does an atomic
    /// addition of a complete tile. Every extent is at most 256.
    Whole,

    /// Consecutive rows of a potentially strided matrix, stored densely. A group has 256 columns, or all columns of a
    /// narrower window. Tile reductions from an ordinary shared array use it.
    Rows([usize; 2]),

    /// Groups of 64 or 128 bytes per row with a matching swizzle. A group has as many columns as [`panel_columns`]
    /// returns, which is 128 bytes except for a window of 64 columns of an 8-bit type. Product pipelines use it for the
    /// matrix inputs that the tensor cores read and for the slabs of a reduced product.
    Swizzled([usize; 2]),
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
///   - `target`: Supplies the compute capability, the threads per block and the blocks per cluster.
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

    if !grid[0].is_multiple_of(target.blocks_per_cluster() as usize) {
        return Err(Error::Invalid { message: "physical grid must be divisible by the cluster dimensions".to_owned() });
    }

    mlir_context.load_dialect(DialectHandle::mosaic_gpu()?)?;

    let compute_capability = target.compute_capability();
    let clustered = target.blocks_per_cluster() != 1;
    let block = [target.threads_per_block() as usize, 1, 1];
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
    let descriptor_initializer_arguments =
        [pointer_type, pointer_type, i64_type, i64_type, pointer_type, pointer_type, i64_type, pointer_type];
    module.body()?.append_operation(func::func(
        "mosaic_gpu_init_tma_desc",
        func::FuncAttributes {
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
        for size in [target.blocks_per_cluster(), 1, 1] {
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
        func::FuncAttributes {
            arguments: vec![pointer_type.into(), pointer_type.into()],
            llvm_emit_c_interface: true,
            ..Default::default()
        },
        function_block.try_into()?,
        location,
    )?)?;

    Ok(module)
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
        DataType::U8 | DataType::F8E4M3FN | DataType::F8E5M2 | DataType::F8E8M0FNU => {
            mlir_context.signless_integer_type(8).as_ref()
        }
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
        return Err(ryft_mlir::Error::internal("the Mosaic GPU source module failed verification").into());
    }

    let mlir_context = module.context();

    let mut has_wgmma = false;
    module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
        if operation.name().as_str() == Ok(nvvm::WGMMA_MMA_ASYNC_OPERATION) {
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
        return Err(ryft_mlir::Error::internal("failed to lower Mosaic GPU operations before serialization").into());
    }

    mlir_context.allow_unregistered_dialects();
    let manager = mosaic_gpu_serde_pass_manager(mlir_context, true, None)?;
    if !manager.run(&module.as_operation()?).is_success() {
        return Err(ryft_mlir::Error::internal("failed to run the Mosaic GPU serialization pass").into());
    }

    if !module.verify()? {
        return Err(ryft_mlir::Error::internal("serialized Mosaic GPU module failed verification").into());
    }

    if mosaic_gpu_serde_version(module)? != Some(i64::from(MOSAIC_GPU_SERDE_VERSION)) {
        return Err(ryft_mlir::Error::internal("serialized Mosaic GPU module has an unexpected serde version").into());
    }

    // Version 0 encodes inherent properties as generic attributes so the runtime can parse them before loading
    // the operations' dialects.
    module
        .as_operation()?
        .bytecode_for_version(0)
        .ok_or_else(|| ryft_mlir::Error::internal("failed to write Mosaic GPU bytecode").into())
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
    let (memref, count) = memref_type(mlir_context, r#type, false)?;
    let pointer_type = mlir_context.llvm_pointer_type(0)?.as_ref();
    let i32_type = mlir_context.signless_integer_type(32);
    let i64_type = mlir_context.signless_integer_type(64);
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
    cast.set_attribute(KERNEL_ARGUMENT_INDEX_ATTRIBUTE, mlir_context.integer_attribute(i32_type, index as i64));
    cast.set_attribute(ORIGINAL_KERNEL_ARGUMENT_ATTRIBUTE, mlir_context.unit_attribute());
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
            TmaWindow::Whole => {
                validate_tma_type(r#type)?;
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
        };

        let count = constant(block, rank)?;

        // The runtime transports 8- and 64-bit floats as unsigned integers of the same width.
        let element = constant(
            block,
            match r#type.data_type() {
                DataType::F8E4M3FN | DataType::F8E5M2 => 1,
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
        block.append_operation(func::call(
            "mosaic_gpu_init_tma_desc",
            func::CallProperties {
                arguments: [descriptor, source_pointer, element, count, sizes, strides, swizzle, window]
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                ..Default::default()
            },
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
    use pretty_assertions::assert_eq;

    use ryft_core::{Layout, StridedLayout, TiledLayout};
    use ryft_mlir::BlockArgumentRef;
    use ryft_mlir::dialects::nvgpu;

    use crate::kernels::gpu::DEFAULT_SHARED_MEMORY_BYTES;
    use crate::kernels::gpu::lowering::tests::{deserialize, integer_constant, producer};
    use crate::kernels::gpu::tests::{named_operations, operations};

    use super::*;

    #[test]
    fn test_build() {
        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap().with_threads_per_block(64).unwrap();
        let module = build(
            &mlir_context,
            &target,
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
        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let module = build(
            &mlir_context,
            &target,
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

        let result = build(
            &mlir_context,
            &target,
            "invalid_cluster",
            &[],
            &SharedMemory::default(),
            &[],
            [3, 1, 1],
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
    fn test_element_type() {
        let mlir_context = Context::new();
        for (data_type, expected) in [
            (DataType::Boolean, "i1"),
            (DataType::U8, "i8"),
            (DataType::F8E4M3FN, "i8"),
            (DataType::F8E5M2, "i8"),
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

        for data_type in [DataType::Token, DataType::I8, DataType::I16, DataType::U16] {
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
            "descriptors",
            &[
                (2, ArrayType::new_static(DataType::I64, [4])),
                (5, ArrayType::new_static(DataType::BF16, [2, 8])),
                (8, ArrayType::new_static(DataType::F32, [256, 1024])),
                (9, ArrayType::new_static(DataType::F8E4M3FN, [256, 512])),
                (10, ArrayType::new_static(DataType::F8E5M2, [256, 512])),
            ],
            &SharedMemory::default(),
            &[
                (1, TmaWindow::Whole),
                (0, TmaWindow::Whole),
                (2, TmaWindow::Rows([16, 512])),
                (2, TmaWindow::Swizzled([64, 32])),
                (3, TmaWindow::Swizzled([64, 512])),
                (4, TmaWindow::Swizzled([128, 64])),
            ],
            [1, 1, 1],
            |_, _, _, descriptors| {
                assert_eq!(descriptors.len(), 6);
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        // Two descriptors address slot 8. Dense rows keep adjacent column groups together. The swizzled
        // layout visits all rows before the next group. A half panel uses a 64-byte swizzle.
        let mut stores = Vec::new();
        let mut calls = Vec::new();
        let mut capture = None;
        let maps = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 768).unwrap();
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
        ];
        assert_eq!(calls.len(), expected.len());
        assert_eq!(stores.len(), 42);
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
