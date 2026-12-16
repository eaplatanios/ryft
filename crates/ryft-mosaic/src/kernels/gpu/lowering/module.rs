//! Builds and serializes the host and device code of a Mosaic GPU kernel.
//!
//! [`build`] constructs a host entry point named `{kernel_name}_mosaic_gpu`. It accepts an XLA stream token and an
//! array of buffer pointers. Each argument retains its native slot through conversion to a flat memref. The host
//! initializes any TMA descriptors before launching the device body with its planned shared memory attributions.
//!
//! [`serialize`] outlines the launch, lowers NVGPU operations and prepares NVVM operations for the runtime. It then
//! applies the pinned Mosaic serialization pass and writes MLIR bytecode version 0.

use ryft_core::{ArrayType, DataType};
use ryft_mlir::dialects::gpu::{Dim3, LaunchProperties};
use ryft_mlir::dialects::llvm::Linkage;
use ryft_mlir::dialects::mosaic::gpu::{mosaic_gpu_serde_pass_manager, mosaic_gpu_serde_version};
use ryft_mlir::dialects::{arith, builtin, func, gpu, llvm, nvvm};
use ryft_mlir::{
    Attribute, Block, Context, DetachedBlock, DialectHandle, Module, Operation, Size, SymbolVisibility, Type, TypeRef,
    UnknownLocationRef, Value, WalkOrder, WalkResult,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

use crate::kernels::gpu::lowering::memory::validate_tma_type;
use crate::kernels::gpu::lowering::validation::validate_array;
use crate::kernels::gpu::lowering::{KernelValue, append};
use crate::kernels::gpu::{Error, Target};

// TODO(eaplatanios): Review this module.

/// Size in bytes of one CUDA tensor map passed by value to the outlined kernel.
pub(super) const TMA_DESCRIPTOR_BYTES: usize = 128;

/// Builds a Mosaic GPU module using the native runtime's host buffer ABI.
///
/// `body` receives the launch block, global argument memrefs, shared attribution memrefs, and TMA descriptor pointers
/// in declaration order. Each `tma_sources` entry indexes `arguments`. The host captures its checked whole window
/// descriptor by value through the pinned native Mosaic ABI. This function terminates the launch block.
///
/// Block arguments 0–11 are `block_id.{x,y,z}`, `thread_id.{x,y,z}`, `grid_dim.{x,y,z}`, and `block_dim.{x,y,z}`.
/// Clustered launches append cluster IDs and grid dimensions in clusters before shared attributions. Arguments 15–17
/// lower to PTX `%nclusterid`, which counts clusters along each axis. Physical grid dimensions count CTAs and must be
/// divisible by the target's cluster dimensions.
///
/// Each global argument pairs its native pointer-array slot with its static dense row-major type. Untiled explicit
/// row-major layouts are accepted. Global and shared memrefs are flat, with one element for scalar arrays.
/// `shared_alignments` supplies one alignment per attribution. [`serialize`] transfers these alignments to the
/// outlined kernel's shared memory globals.
#[allow(clippy::too_many_arguments)]
pub(super) fn build<'c, 't, B>(
    mlir_context: &'c Context<'t>,
    target: &Target,
    kernel_name: &str,
    arguments: &[(usize, ArrayType)],
    shared_storage_types: &[ArrayType],
    shared_alignments: &[usize],
    tma_sources: &[usize],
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
    if arguments.len() > i32::MAX as usize
        || arguments.iter().any(|(slot, _)| *slot > i32::MAX as usize)
        || grid.iter().any(|size| *size == 0 || *size > i64::MAX as usize)
    {
        return Err(Error::Invalid {
            message: "kernel argument count or launch grid exceeds the native ABI".to_owned(),
        });
    }
    if !grid[0].is_multiple_of(target.blocks_per_cluster() as usize) {
        return Err(Error::Invalid { message: "physical grid must be divisible by the cluster dimensions".to_owned() });
    }
    if shared_alignments.len() != shared_storage_types.len()
        || shared_alignments.iter().any(|alignment| !matches!(alignment, 16 | 128 | 256))
    {
        return Err(Error::Invalid {
            message: "shared attribution alignments must match storage and be 16, 128, or 256 bytes".to_owned(),
        });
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

    // Every kernel declares the TMA descriptor initializer and a scratch global in constant memory. The runtime
    // supplies its size.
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

    // The host entry point takes the XLA stream token followed by the kernel argument pointer array.
    let mut function_block = mlir_context.block(&[(pointer_type, location), (pointer_type, location)]);
    let token_pointer = function_block.argument(0)?.as_ref();
    let buffers = function_block.argument(1)?.as_ref();
    let token_type = mlir_context.gpu_async_token_type()?.as_ref();
    let token =
        append(&mut function_block, builtin::unrealized_conversion_cast(&[token_pointer], &[token_type], location)?)?;

    let mut memrefs = Vec::with_capacity(arguments.len());
    for (index, r#type) in arguments {
        memrefs.push(kernel_argument(mlir_context, &mut function_block, buffers, *index, r#type, location)?);
    }

    let mut dimensions = Vec::with_capacity(6);
    for size in grid.into_iter().chain(block) {
        let size = mlir_context.integer_attribute(index_type, size as i64);
        dimensions.push(append(&mut function_block, arith::constant(size, location)?)?);
    }
    let dynamic_shared_memory_size =
        append(&mut function_block, arith::constant(mlir_context.integer_attribute(i32_type, 0), location)?)?;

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

    let configuration_count = if clustered { 18 } else { 12 };
    let mut launch_types = vec![(index_type.as_ref(), location); configuration_count];
    for r#type in shared_storage_types {
        let (memref, _) = memref_type(mlir_context, r#type, true)?;
        launch_types.push((memref, location));
    }
    let mut launch_block = mlir_context.block(&launch_types);
    let shared = (configuration_count..launch_types.len())
        .map(|index| launch_block.argument(index).map(|argument| argument.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;

    let descriptors = tma_descriptors(
        mlir_context,
        &mut function_block,
        &mut launch_block,
        buffers,
        arguments,
        tma_sources,
        location,
    )?;
    body(&mut launch_block, &memrefs, &shared, &descriptors)?;
    launch_block.append_operation(gpu::terminator(location)?)?;

    let mut launch = function_block.append_operation(gpu::launch(
        LaunchProperties {
            async_dependencies: vec![token],
            grid_size: Dim3 { x: dimensions[0], y: dimensions[1], z: dimensions[2] },
            block_size: Dim3 { x: dimensions[3], y: dimensions[4], z: dimensions[5] },
            cluster_size: cluster_dimensions,
            dynamic_shared_memory_size: Some(dynamic_shared_memory_size),
            module: None,
            function: None,
            workgroup_attributions: Some(shared_storage_types.len()),
            async_object: None,
            cooperative: false,
            is_async: true,
        },
        launch_block.try_into()?,
        location,
    )?)?;

    let alignments = shared_alignments
        .iter()
        .map(|&alignment| {
            mlir_context.dictionary_attribute(&[mlir_context.named_attribute(
                mlir_context.identifier("llvm.align"),
                mlir_context.integer_attribute(mlir_context.signless_integer_type(64), alignment as i64),
            )])
        })
        .collect::<Vec<_>>();
    launch.set_attribute(gpu::WORKGROUP_ATTRIBUTION_ATTRIBUTES_ATTRIBUTE, mlir_context.array_attribute(&alignments));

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

/// Converts an admitted scalar data type to its native storage element type. Integer signedness is an operation
/// property, so all integer memrefs use signless MLIR integers. Boolean storage uses `i1` with one byte per element.
pub(super) fn element_type<'c, 't>(
    mlir_context: &'c Context<'t>,
    data_type: DataType,
) -> Result<TypeRef<'c, 't>, Error> {
    Ok(match data_type {
        DataType::Boolean => mlir_context.signless_integer_type(1).as_ref(),
        DataType::U8 | DataType::F8E4M3FN | DataType::F8E8M0FNU => mlir_context.signless_integer_type(8).as_ref(),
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

/// Serializes verified IR with the pinned Mosaic source version. This replaces the module's operations with their
/// stable serialized forms in place and enables unregistered dialects in the module's context. Callers use a fresh
/// compilation context and retain the resulting bytecode.
pub(in crate::kernels::gpu) fn serialize(module: &Module<'_, '_>) -> Result<Vec<u8>, Error> {
    if !module.verify()? {
        return Err(ryft_mlir::Error::internal("the Mosaic GPU source module failed verification").into());
    }

    let mlir_context = module.context();

    // GPU outlining drops the launch's attribution dictionaries. Preserve each alignment so GPU-to-NVVM conversion
    // applies it to the corresponding shared memory global. The runtime skips launches that are already outlined.
    let mut launch_alignments = Vec::new();
    let mut has_wgmma = false;
    module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
        match operation.name().as_str() {
            Ok("gpu.launch") => {
                launch_alignments.push(operation.attribute(gpu::WORKGROUP_ATTRIBUTION_ATTRIBUTES_ATTRIBUTE));
            }
            Ok(nvvm::WGMMA_MMA_ASYNC_OPERATION) => has_wgmma = true,
            _ => {}
        }
        WalkResult::Advance
    });
    let launch_alignments = launch_alignments.into_iter().collect::<Result<Vec<_>, _>>()?;
    if launch_alignments.len() > 1 {
        return Err(ryft_mlir::Error::internal("the Mosaic GPU source must contain at most one launch").into());
    }

    let mut outlining = mlir_context.pass_manager()?;
    outlining.add_pass(gpu::create_gpu_kernel_outlining_pass()?);
    if !outlining.run(&module.as_operation()?).is_success() {
        return Err(ryft_mlir::Error::internal("failed to outline Mosaic GPU kernels").into());
    }

    let mut functions = Vec::new();
    module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
        if operation.name().as_str() == Ok("gpu.func") {
            functions.push(operation);
        }
        WalkResult::Advance
    });
    for mut function in functions {
        if let Some(Some(alignments)) = launch_alignments.first() {
            function.set_attribute(gpu::WORKGROUP_ATTRIBUTION_ATTRIBUTES_ATTRIBUTE, *alignments);
        }
    }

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

/// Attribute identifying a native buffer argument in the pinned Mosaic lowering.
const KERNEL_ARGUMENT_INDEX_ATTRIBUTE: &str = "mosaic_gpu.from_kernel_arg_idx";

/// Attribute identifying the original host memref cast before native lowering.
const ORIGINAL_KERNEL_ARGUMENT_ATTRIBUTE: &str = "mosaic_gpu.original_kernel_arg";

/// Loads the pointer at `buffers[index]` and wraps it in a rank-1 memref descriptor for the array's elements in
/// row-major order. The native lowering uses the original argument index to identify the buffer.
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

/// Initializes CUDA tensor maps on the host. The runtime accepts a single LLVM array argument by value, so the
/// launch captures one aligned array and addresses each descriptor at its original offset.
fn tma_descriptors<'c, 't>(
    mlir_context: &'c Context<'t>,
    block: &mut DetachedBlock<'c, 't>,
    launch: &mut DetachedBlock<'c, 't>,
    buffers: KernelValue<'c, 't>,
    arguments: &[(usize, ArrayType)],
    sources: &[usize],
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
    for (index, &source) in sources.iter().enumerate() {
        let (slot, r#type) = arguments.get(source).ok_or_else(|| Error::Invalid {
            message: "the TMA source parameter exceeds the native argument list".to_owned(),
        })?;
        validate_tma_type(r#type)?;

        let shape = r#type.static_shape().unwrap();
        let shape = shape.dimensions();
        let descriptor = address(block, storage, byte, TMA_DESCRIPTOR_BYTES * index)?;

        let source_slot = address(block, buffers, pointer_type, *slot)?;
        let source_pointer = append(block, llvm::load(source_slot, pointer_type, None, false, location)?)?;

        // The host initializer takes strides in elements and converts to byte strides for CUDA. These dense
        // descriptors cover the entire source, so the window and global size vectors are identical.
        let count = constant(block, shape.len())?;
        let sizes = append(block, llvm::alloca(count, integer_type, pointer_type, Some(8), false, location)?)?;
        let strides = append(block, llvm::alloca(count, integer_type, pointer_type, Some(8), false, location)?)?;
        for (axis, &extent) in shape.iter().enumerate() {
            let size = constant(block, extent)?;
            let size_pointer = address(block, sizes, integer_type.as_ref(), axis)?;
            block.append_operation(llvm::store(size, size_pointer, None, false, location)?)?;
            let stride = constant(block, shape[axis + 1..].iter().product())?;
            let stride_pointer = address(block, strides, integer_type.as_ref(), axis)?;
            block.append_operation(llvm::store(stride, stride_pointer, None, false, location)?)?;
        }

        // These are the runtime element codes. A 64-bit float uses the same raw transport as an unsigned integer.
        let element = constant(
            block,
            match r#type.data_type() {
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
        let swizzle = constant(block, 16)?;
        block.append_operation(func::call(
            "mosaic_gpu_init_tma_desc",
            func::CallProperties {
                arguments: [descriptor, source_pointer, element, count, sizes, strides, swizzle, sizes]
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

/// Returns the flat memref type and its element count. Shared storage uses CUDA address space `3`.
fn memref_type<'c, 't>(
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

    use crate::kernels::gpu::lowering::tests::{deserialize, operations, producer};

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
            &[ArrayType::new_static(DataType::F32, [2, 3])],
            &[16],
            &[],
            [2, 1, 1],
            |block, arguments, shared, _descriptors| {
                assert_eq!(arguments.len(), 2);
                assert_eq!(arguments[0].r#type()?.to_string(), "memref<1xi32>");
                assert_eq!(arguments[1].r#type()?.to_string(), "memref<6xf32>");
                assert_eq!(shared.len(), 1);
                assert_eq!(shared[0].r#type()?.to_string(), "memref<6xf32, 3>");
                assert_eq!(block.arguments().count(), 13);
                assert_eq!(block.argument(12)?.as_ref(), shared[0]);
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
    fn test_build_cluster() {
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let module = build(
            &mlir_context,
            &target,
            "clustered",
            &[],
            &[ArrayType::scalar(DataType::F32)],
            &[16],
            &[],
            [4, 1, 1],
            |block, arguments, shared, _| {
                assert_eq!(arguments.len(), 0);
                assert_eq!(block.arguments().count(), 19);
                assert_eq!(block.argument(18)?.as_ref(), shared[0]);
                assert_eq!(block.argument(12)?.r#type()?.to_string(), "index");
                assert_eq!(block.argument(15)?.r#type()?.to_string(), "index");
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        let mut segments = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("gpu.launch") {
                segments.push(operation.attribute("operandSegmentSizes").unwrap().unwrap().to_string());
            }
        }
        assert_eq!(segments, vec!["array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>"]);

        assert!(matches!(
            build(&mlir_context, &target, "invalid_cluster", &[], &[], &[], &[], [3, 1, 1], |_, _, _, _| Ok(())),
            Err(Error::Invalid { message }) if message == "physical grid must be divisible by the cluster dimensions",
        ));
    }

    #[test]
    fn test_build_rejects_invalid_grid() {
        let mlir_context = Context::new();
        let result =
            build(&mlir_context, &Target::new(9, 0).unwrap(), "empty", &[], &[], &[], &[], [0, 1, 1], |_, _, _, _| {
                panic!("invalid launch must be rejected before body construction")
            });
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "kernel argument count or launch grid exceeds the native ABI",
        ));
    }

    #[test]
    fn test_build_rejects_invalid_argument_slot() {
        let mlir_context = Context::new();
        let result = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            "invalid_slot",
            &[(i32::MAX as usize + 1, ArrayType::scalar(DataType::I32))],
            &[],
            &[],
            &[],
            [1, 1, 1],
            |_, _, _, _| panic!("invalid launch must be rejected before body construction"),
        );
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "kernel argument count or launch grid exceeds the native ABI",
        ));
    }

    #[test]
    fn test_build_rejects_invalid_alignments() {
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let shared = [ArrayType::scalar(DataType::F32)];
        for alignments in [&[][..], &[32]] {
            let result =
                build(&mlir_context, &target, "invalid", &[], &shared, alignments, &[], [1, 1, 1], |_, _, _, _| {
                    panic!("invalid alignment must be rejected before body construction")
                });
            assert!(matches!(
                result,
                Err(Error::Invalid { message })
                    if message == "shared attribution alignments must match storage and be 16, 128, or 256 bytes",
            ));
        }
    }

    #[test]
    fn test_element_type() {
        let mlir_context = Context::new();
        for (data_type, expected) in [
            (DataType::Boolean, "i1"),
            (DataType::U8, "i8"),
            (DataType::F8E4M3FN, "i8"),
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
            &[ArrayType::new_static(DataType::F32, [4])],
            &[16],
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
    fn test_serialize_shared_alignments() {
        let mlir_context = Context::new();
        let module = build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            "aligned_buffers",
            &[],
            &[
                ArrayType::scalar(DataType::U64),
                ArrayType::new_static(DataType::F32, [32]),
                ArrayType::new_static(DataType::F16, [128]),
            ],
            &[16, 128, 256],
            &[],
            [1, 1, 1],
            |_, _, _, _| Ok(()),
        )
        .unwrap();

        serialize(&module).unwrap();
        let mut attributes = Vec::new();
        for operation in operations(&module) {
            if let Some(value) = operation.attribute(gpu::WORKGROUP_ATTRIBUTION_ATTRIBUTES_ATTRIBUTE).unwrap() {
                attributes.push(value.to_string());
            }
        }
        assert_eq!(attributes, vec!["[{llvm.align = 16 : i64}, {llvm.align = 128 : i64}, {llvm.align = 256 : i64}]"]);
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
            &[r#type],
            &[16],
            &[],
            [1, 1, 1],
            |block, arguments, shared, _descriptors| {
                let index = append(
                    block,
                    arith::constant(mlir_context.integer_attribute(mlir_context.index_type(), 0), location)?,
                )?;
                let token = append(
                    block,
                    nvgpu::device_async_copy(shared[0], &[index], arguments[0], &[index], 1, None, false, location)?,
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
            &[(2, ArrayType::new_static(DataType::I64, [4])), (5, ArrayType::new_static(DataType::BF16, [2, 8]))],
            &[],
            &[],
            &[1, 0],
            [1, 1, 1],
            |_, _, _, descriptors| {
                assert_eq!(descriptors.len(), 2);
                Ok(())
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());

        // The descriptor order differs from both parameter order and the slots in the host pointer array.
        let mut stores = Vec::new();
        let mut calls = Vec::new();
        let mut capture = None;
        let maps = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 256).unwrap();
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
        assert_eq!(calls.len(), 2);
        assert_eq!(stores.len(), 6);
        for (index, (slot, code, sizes, strides)) in
            [(5, 7, &[2, 8][..], &[8, 1][..]), (2, 10, &[4][..], &[1][..])].into_iter().enumerate()
        {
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
            for (argument, expected) in [(element, code), (rank, sizes.len() as i64), (swizzle, 16)] {
                assert_eq!(producer(argument).integer_attribute("value").unwrap().signless_value(), expected);
            }

            assert_eq!(shape, window);
            for (pointer, expected) in [(shape, sizes), (steps, strides)] {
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
