//! Runs a Mosaic GPU kernel on storage borrowed from PyTorch. See `square.py` for the caller's side of the borrow and
//! `test_square.py` for the commands that build this library and run the example by hand.

use std::env;
use std::error::Error;
use std::ffi::{c_char, c_void};
use std::panic::catch_unwind;
use std::path::PathBuf;
use std::sync::OnceLock;

use ryft_core::{ArrayType, DataType, MeshAxis, MeshAxisType};
use ryft_kernels::KernelSchedule;
use ryft_macros::kernel;
use ryft_mosaic::kernels::gpu::{Compiler, Options, Target};
use ryft_mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft_pjrt::{
    BufferSpecification, BufferType, ClientOptions, GpuClientOptions, GpuMemoryAllocator, Value, load_plugin,
};
use ryft_xla::{Array as XlaArray, CompilationOptions, CompiledFunction, KernelCompilerBinding, Session};

/// Number of elements in every vector that the kernels accept.
const ELEMENTS: usize = 512;

/// Squares a vector into a separate output, with one program per block of 128 elements.
#[kernel(crate = "ryft_kernels", grid(i = 4))]
fn square(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
    #[inout(data_type = F32, rank = 1, block = [128], index = [i])] output: &mut Array,
) {
    let x = input.load();
    output.store(x * x);
}

/// Squares a vector in its own storage.
#[kernel(crate = "ryft_kernels", grid(i = 4))]
fn square_in_place(#[inout(data_type = F32, rank = 1, block = [128], index = [i])] input: &mut Array) {
    let x = input.load();
    input.store(x * x);
}

/// Compiled kernels that every call shares. Only the executables and their device context survive a call.
struct Square {
    /// Session that owns the device context of both executables.
    session: Session,

    /// Squares an input into a separate output allocation.
    separate: CompiledFunction<(ArrayType, ArrayType), ArrayType>,

    /// Squares one allocation in place.
    in_place: CompiledFunction<ArrayType, ArrayType>,
}

impl Square {
    /// Compiles both kernels for the only visible CUDA device, which must be `cuda:0`.
    fn compile() -> Result<Self, Box<dyn Error>> {
        let path = PathBuf::from(env::var_os("PJRT_PLUGIN_CUDA_13_LIB").ok_or("set PJRT_PLUGIN_CUDA_13_LIB")?);
        let session = Session::builder()
            .plugin(load_plugin(&path)?)
            .client_options(ClientOptions::GPU(GpuClientOptions {
                allocator: GpuMemoryAllocator::BFC { memory_fraction: 0.1, preallocate: false },
                ..Default::default()
            }))
            .build()?;
        let [device]: [_; 1] = session.client().addressable_devices()?.try_into().map_err(|_| "expected one GPU")?;
        if device.local_hardware_id()? != Some(0) {
            return Err("expected the PJRT device to be cuda:0".into());
        }
        let Value::String(capability) = device.attribute("compute_capability")? else {
            return Err("missing CUDA compute capability".into());
        };
        let (major, minor) = capability.split_once('.').ok_or("invalid CUDA compute capability")?;
        let binding = KernelCompilerBinding::new(
            Compiler,
            Target::new(major.parse()?, minor.parse()?)?,
            Options::default(),
            KernelSchedule::default(),
            MosaicGpuCustomCallAdapter,
            4,
        )?;
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?;
        let session = session.with_device_mesh(mesh.clone());
        let options = CompilationOptions::new(mesh).with_kernel_compiler_binding(binding);
        let vector = ArrayType::new_static(DataType::F32, [ELEMENTS]);
        let separate = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
            |_, _, (x, y)| Ok(square(&x, &y)?),
            vec![],
            (vector.clone(), vector.clone()),
            &session,
            options.clone().with_donation_flags((false, true)),
        )?;
        let in_place = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, x| Ok(square_in_place(&x)?),
            vec![],
            vector,
            &session,
            options.with_donation_flags(true),
        )?;
        if separate.unusable_donations().iter().chain(in_place.unusable_donations()).any(|&unused| unused) {
            return Err("the executable cannot reuse the supplied output".into());
        }
        Ok(Self { session, separate, in_place })
    }

    /// Runs the kernel that matches the two addresses and waits for its result.
    ///
    /// # Safety
    ///
    /// The caller upholds the storage and stream requirements of [`ryft_square`].
    unsafe fn execute(&self, input: *mut c_void, output: *mut c_void) -> Result<(), Box<dyn Error>> {
        let device = self.session.client().lookup_addressable_device(0)?;
        let borrow = |pointer, mutable| -> Result<XlaArray, Box<dyn Error>> {
            // The producer stream has finished. PyTorch retains the allocation through completion and remains
            // responsible for freeing it. Only the output view may be donated to the compiled function.
            let buffer = unsafe {
                self.session.client().borrowed_on_device_buffer_with_mutability(
                    pointer,
                    || {},
                    BufferSpecification::new(BufferType::F32, [ELEMENTS as u64]),
                    device.clone(),
                    None,
                    mutable,
                )?
            };
            Ok(XlaArray::from_addressable_buffers(
                &self.session,
                ArrayType::new_static(DataType::F32, [ELEMENTS]),
                self.session.device_mesh()?.clone(),
                None,
                vec![buffer],
            )?)
        };

        // Import each allocation once, even if the caller supplied two different tensors pointing at the same storage.
        let destination = borrow(output, true)?;
        let result = if input == output {
            self.in_place.executable().execute_async(&self.session, destination).r#await()?
        } else {
            let inputs = (borrow(input, false)?, destination);
            self.separate.executable().execute_async(&self.session, inputs).r#await()?
        };
        let buffer = result.addressable_shards().next().and_then(|shard| shard.buffer()).ok_or("missing output")?;

        // Inspect the address only while the completed result still owns its view.
        if unsafe { buffer.unsafe_pointer()? } != output.addr() {
            return Err("PJRT did not reuse the supplied output".into());
        }
        Ok(())
    }
}

/// Squares a contiguous vector of 512 `f32` values on the sole visible CUDA device. Returns zero on success and
/// writes a NUL-terminated diagnostic on failure if the caller provided space.
///
/// # Safety
///
/// The caller must finish earlier uses of both allocations, retain them and exclude concurrent access until the
/// call returns. The output must be writable and the input readable. They may coincide exactly. On failure the
/// caller must synchronize the device before releasing either allocation in case submission partially succeeded.
/// A non-null `error` must point to at least `capacity` writable host bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryft_square(
    input: *mut c_void,
    output: *mut c_void,
    elements: usize,
    device: i32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    static SQUARE: OnceLock<Result<Square, String>> = OnceLock::new();
    let result = catch_unwind(|| -> Result<(), String> {
        if elements != ELEMENTS || device != 0 {
            return Err("expected 512 elements on cuda:0".into());
        }
        let bytes = ELEMENTS * size_of::<f32>();
        for pointer in [input, output] {
            if pointer.is_null() || !pointer.addr().is_multiple_of(256) || pointer.addr().checked_add(bytes).is_none() {
                return Err("expected a valid 256-byte aligned device address".into());
            }
        }
        if input != output && input.addr().abs_diff(output.addr()) < bytes {
            return Err("input and output partially overlap".into());
        }
        let kernel =
            SQUARE.get_or_init(|| Square::compile().map_err(|e| e.to_string())).as_ref().map_err(Clone::clone)?;
        unsafe { kernel.execute(input, output) }.map_err(|e| e.to_string())
    });
    let message = match &result {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message.as_str(),
        Err(_) => "panic during kernel compilation or execution",
    };
    if !error.is_null() && capacity > 0 {
        let length = message.floor_char_boundary(capacity - 1);
        unsafe {
            error.copy_from_nonoverlapping(message.as_ptr().cast(), length);
            error.add(length).write(0);
        }
    }
    1
}
