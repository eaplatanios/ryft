//! NVFP4 quantization of NVIDIA [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) on resident XLA
//! buffers.
//!
//! [`TransformerEngineQuantizer`] stages custom calls into the C API of a Transformer Engine library, which
//! [`transformer_engine_runtime_provider`] loads from a path that the caller trusts. The calls read and write
//! buffers that XLA owns on the stream of the invocation, and the random state of the stochastic rounding is an
//! input of the call. The library reports errors by throwing C++ exceptions. A small C++ guard that this crate
//! compiles for the `transformer-engine` feature converts them to errors before they reach Rust. The products of
//! the quantized matrices use the [cuBLASLt calls](super::cublaslt) of the CUDA kernel runtime.
//!
//! An exception unwinds through the Rust frames between the entry point and the guard. That is only defined when
//! panics unwind, so this module does not compile with `panic = "abort"`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(unix)]
use std::mem::forget;

use libloading::Library;

#[cfg(unix)]
use libloading::os::unix::{Library as UnixLibrary, RTLD_GLOBAL, RTLD_NOW};

use ryft_core::{
    ArrayType, BlockGlobalScale, BlockQuantizedValue, BlockQuantizer, BlockScaleFormat, Concatenate,
    ConvertElementType, CustomCall, CustomCallOperation, DataType, DotDimensionNumbers, Fill, Mul, ProgramError,
    RandomAlgorithm, RandomState, ReducePrecision, Reshape, Slice, TypeError, Typed, Value,
};
use ryft_pjrt::Client;
use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput,
    FfiOutput, FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_xla::{
    CustomCallOperationExtension, Error as XlaError, ExecutionResources, FfiCallFrameExtension, RuntimeError,
    RuntimeExtension, RuntimeProvider, RuntimeRequirement,
};

use crate::drivers::CudaDriver;
use crate::ffi::CUstream_st;
use crate::xla::cublaslt::{
    TILE_ROWS, Tracer, invocation_stream, is_whole_device_array, scaled_matmul, tiled_scale_count, untile_scales,
};
use crate::xla::nvfp4::pack_sharding;
use crate::xla::pjrt::ClientExtension;
use crate::xla::replicated_outputs;
use crate::{CudaVersion, Error};

#[cfg(panic = "abort")]
compile_error!("the `transformer-engine` feature of `ryft-cuda` requires `panic = \"unwind\"`");

/// Identifier of the Transformer Engine runtime, which [`transformer_engine_runtime_provider`] implements.
/// Programs that a [`TransformerEngineQuantizer`] stages require it.
pub const TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER: &str = "ryft.cuda.transformer-engine";

/// Version of the contract between the staged calls and their handlers. Version 1 uses the C API of Transformer
/// Engine 2.22.
const ABI_VERSION: u32 = 1;

/// Custom call target that quantizes a matrix by rows and its Hadamard transform by columns.
const PAIR_CUSTOM_CALL_TARGET: &str = "ryft.cuda.transformer-engine.quantize_with_hadamard";

/// Custom call target that quantizes a matrix by rows.
const ROWS_CUSTOM_CALL_TARGET: &str = "ryft.cuda.transformer-engine.quantize_rows";

/// Custom call target that quantizes a matrix in square tiles, optionally together with its transpose.
const TILES_CUSTOM_CALL_TARGET: &str = "ryft.cuda.transformer-engine.quantize_tiles";

/// Name of the native type through which the handlers borrow their [`TransformerEngine`].
const RUNTIME_TYPE_NAME: &str = "ryft.cuda.transformer-engine.runtime";

/// Type ID under which a session supplies its [`TransformerEngine`] to the handlers.
const RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(RUNTIME_TYPE_NAME);

/// Signs of the Hadamard transform. Bit `i` negates element `i` of every block of 16 elements. The mask equals
/// that of [`ryft_core::BlockScaledDotConfiguration::apply_hadamard_transform`] and the default of Transformer
/// Engine.
const SIGN_MASK: c_int = 0xd7e8;

/// `NVTE_DELAYED_TENSOR_SCALING`, the scaling mode of tensors that are not quantized.
const SCALING_NONE: c_int = 0;

/// `NVTE_NVFP4_1D_SCALING`.
const SCALING_NVFP4: c_int = 4;

/// `kNVTEInt64`.
const DATA_TYPE_INT64: c_int = 3;

/// `kNVTEFloat32`.
const DATA_TYPE_FLOAT32: c_int = 4;

/// `kNVTEBFloat16`.
const DATA_TYPE_BFLOAT16: c_int = 6;

/// `kNVTEFloat8E4M3`.
const DATA_TYPE_FLOAT8_E4M3: c_int = 7;

/// `kNVTEFloat4E2M1`.
const DATA_TYPE_FLOAT4_E2M1: c_int = 10;

/// `kNVTERowwiseData`.
const PARAMETER_ROWWISE_DATA: c_int = 0;

/// `kNVTEColumnwiseData`.
const PARAMETER_COLUMNWISE_DATA: c_int = 1;

/// `kNVTEAmax`.
const PARAMETER_MAXIMUM: c_int = 3;

/// `kNVTERowwiseScaleInv`.
const PARAMETER_ROWWISE_SCALES: c_int = 4;

/// `kNVTEColumnwiseScaleInv`.
const PARAMETER_COLUMNWISE_SCALES: c_int = 5;

/// `kNVTEColumnwiseAmax`.
const PARAMETER_COLUMNWISE_MAXIMUM: c_int = 6;

/// `kNVTEWithGEMMSwizzledScales`.
const PARAMETER_TILED_SCALES: c_int = 7;

/// `kNVTEQuantizationConfigRNGState`.
const QUANTIZATION_RANDOM_STATE: c_int = 4;

/// `kNVTEQuantizationConfigNVFP42DQuantization`.
const QUANTIZATION_SQUARE_TILES: c_int = 5;

/// `kNVTEQuantizationConfigStochasticRounding`.
const QUANTIZATION_STOCHASTIC_ROUNDING: c_int = 6;

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct NvteTensor {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct NvteQuantizationConfiguration {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `NVTEShape`.
#[repr(C)]
struct NvteShape {
    /// Extents of the leading `rank` dimensions.
    extents: [usize; 15],

    /// Number of dimensions.
    rank: usize,
}

/// `NVTEBasicTensor`, which describes one buffer of a tensor.
#[repr(C)]
struct NvteBasicTensor {
    /// Address of the first element.
    data: *mut c_void,

    /// Element type as an `NVTEDType`.
    data_type: c_int,

    /// Shape of the buffer.
    shape: NvteShape,
}

unsafe extern "C" {
    /// Calls `call(data)` and returns zero. If the call throws a C++ exception, copies its description to the
    /// `capacity` bytes at `message` as a NUL-terminated string and returns one.
    fn ryft_transformer_engine_guard(
        call: unsafe extern "C-unwind" fn(*mut c_void),
        data: *mut c_void,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

/// Serializes the handlers of every session in the process, because the library documents no thread safety.
static CALLS: Mutex<()> = Mutex::new(());

/// Loaded entry points of a Transformer Engine library. Every entry point may throw a C++ exception, so all calls
/// go through [`Self::guard`].
struct TransformerEngine {
    /// Keeps the library loaded. The library registers thread-local C++ state and CUDA modules, so it stays
    /// loaded for the rest of the process.
    _library: ManuallyDrop<Library>,

    /// CUDA driver that checks the stream of each invocation against its current context.
    driver: CudaDriver,

    /// `nvte_create_tensor`.
    create_tensor: unsafe extern "C-unwind" fn(c_int) -> *mut NvteTensor,

    /// `nvte_destroy_tensor`.
    destroy_tensor: unsafe extern "C-unwind" fn(*mut NvteTensor),

    /// `nvte_set_tensor_param_v2`.
    set_tensor_parameter: unsafe extern "C-unwind" fn(*mut NvteTensor, c_int, *const c_void, usize),

    /// `nvte_create_quantization_config`.
    create_quantization: unsafe extern "C-unwind" fn() -> *mut NvteQuantizationConfiguration,

    /// `nvte_destroy_quantization_config`.
    destroy_quantization: unsafe extern "C-unwind" fn(*mut NvteQuantizationConfiguration),

    /// `nvte_set_quantization_config_attribute`.
    set_quantization_attribute:
        unsafe extern "C-unwind" fn(*mut NvteQuantizationConfiguration, c_int, *const c_void, usize),

    /// `nvte_hadamard_transform_amax`, which writes the maxima of a matrix and of its transform.
    transform_maxima: unsafe extern "C-unwind" fn(*mut NvteTensor, *mut NvteTensor, c_int, c_int, *mut CUstream_st),

    /// `nvte_quantize_with_hadamard_transform`.
    quantize_with_transform: unsafe extern "C-unwind" fn(
        *mut NvteTensor,
        *mut NvteTensor,
        *mut NvteTensor,
        *mut NvteQuantizationConfiguration,
        *mut CUstream_st,
    ),

    /// `nvte_quantize_v2`.
    quantize: unsafe extern "C-unwind" fn(
        *mut NvteTensor,
        *mut NvteTensor,
        *mut NvteQuantizationConfiguration,
        *mut CUstream_st,
    ),
}

impl TransformerEngine {
    /// Loads the library at `path` and a driver compatible with the CUDA major version of the PJRT plugin.
    fn load(path: &PathBuf, version: CudaVersion) -> Result<Self, RuntimeError> {
        let unavailable = |reason: String| RuntimeError::InvalidConfiguration {
            identifier: TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER.into(),
            reason,
        };

        // The library calls NVRTC without naming it as a dependency. Loading NVRTC first with global visibility
        // lets the loader resolve those calls. Without it, loading the library itself reports the missing symbols.
        #[cfg(unix)]
        for name in ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"] {
            // SAFETY: Load only a vendor library from the trusted search path. It stays loaded for the process.
            if let Ok(library) = unsafe { UnixLibrary::open(Some(name), RTLD_NOW | RTLD_GLOBAL) } {
                forget(library);
                break;
            }
        }

        // SAFETY: The caller of `transformer_engine_runtime_provider` trusts the library at this path.
        let library = unsafe { Library::new(path) }
            .map_err(|error| unavailable(format!("failed to load `{}`: {error}", path.display())))?;

        // The initializers of the library have run, so it also stays loaded when an entry point is missing.
        let library = ManuallyDrop::new(library);

        macro_rules! symbol {
            ($symbol:literal) => {
                // SAFETY: The field types match the declarations in the headers of Transformer Engine 2.22.
                *unsafe { library.get(concat!($symbol, "\0").as_bytes()) }.map_err(|error| {
                    unavailable(format!(
                        "`{}` lacks `{}`, which Transformer Engine 2.22 provides: {error}",
                        path.display(),
                        $symbol,
                    ))
                })?
            };
        }

        // Check the entry points first, so that a library without them is reported on a host without a CUDA driver.
        let driver = CudaDriver::load(version).map_err(|error| unavailable(error.to_string()))?;

        let create_tensor = symbol!("nvte_create_tensor");
        let destroy_tensor = symbol!("nvte_destroy_tensor");
        let set_tensor_parameter = symbol!("nvte_set_tensor_param_v2");
        let create_quantization = symbol!("nvte_create_quantization_config");
        let destroy_quantization = symbol!("nvte_destroy_quantization_config");
        let set_quantization_attribute = symbol!("nvte_set_quantization_config_attribute");
        let transform_maxima = symbol!("nvte_hadamard_transform_amax");
        let quantize_with_transform = symbol!("nvte_quantize_with_hadamard_transform");
        let quantize = symbol!("nvte_quantize_v2");

        Ok(Self {
            _library: library,
            driver,
            create_tensor,
            destroy_tensor,
            set_tensor_parameter,
            create_quantization,
            destroy_quantization,
            set_quantization_attribute,
            transform_maxima,
            quantize_with_transform,
            quantize,
        })
    }

    /// Runs `call` and converts a C++ exception that it throws to an [`FfiError`]. `call` must only call entry
    /// points of this library and must not panic, because the guard would also catch the panic.
    fn guard<F: FnMut()>(mut call: F) -> Result<(), FfiError> {
        /// Calls the closure that `data` points to.
        unsafe extern "C-unwind" fn trampoline<F: FnMut()>(data: *mut c_void) {
            // SAFETY: `data` is the exclusive reference to the closure that `guard` passes below.
            unsafe { (*data.cast::<F>())() }
        }

        let mut message = [0 as c_char; 512];

        // SAFETY: The guard calls `trampoline` once with the closure, which outlives the call, and writes at most
        // `message.len()` bytes that end with a NUL.
        let status = unsafe {
            ryft_transformer_engine_guard(trampoline::<F>, (&raw mut call).cast(), message.as_mut_ptr(), message.len())
        };
        if status == 0 {
            return Ok(());
        }

        // SAFETY: The guard wrote a NUL-terminated string.
        let message = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
        Err(FfiError::internal(format!("Transformer Engine failed: {message}")))
    }
}

/// Handles of one call into the library, released when the call leaves scope. The library only reads them
/// while it enqueues work, so they do not have to outlive that work.
struct Handles<'o> {
    /// Entry points that created the handles.
    api: &'o TransformerEngine,

    /// Tensor descriptions.
    tensors: Vec<*mut NvteTensor>,

    /// Quantization settings.
    quantization: *mut NvteQuantizationConfiguration,
}

impl<'o> Handles<'o> {
    /// Creates an empty set of handles with room for `tensors` tensor descriptions.
    fn new(api: &'o TransformerEngine, tensors: usize) -> Self {
        Self { api, tensors: Vec::with_capacity(tensors), quantization: ptr::null_mut() }
    }

    /// Creates a tensor description with the scaling mode `mode`.
    fn tensor(&mut self, mode: c_int) -> Result<*mut NvteTensor, FfiError> {
        let (api, mut tensor) = (self.api, ptr::null_mut());

        // SAFETY: The entry point takes a scaling mode and returns a new handle.
        TransformerEngine::guard(|| tensor = unsafe { (api.create_tensor)(mode) })?;
        if tensor.is_null() {
            return Err(FfiError::internal("Transformer Engine returned no tensor"));
        }
        self.tensors.push(tensor);
        Ok(tensor)
    }

    /// Sets the buffer `parameter` of `tensor` to the `extents` elements of `data_type` at `data`.
    fn set(
        &self,
        tensor: *mut NvteTensor,
        parameter: c_int,
        data: *mut c_void,
        data_type: c_int,
        extents: &[usize],
    ) -> Result<(), FfiError> {
        let mut shape = NvteShape { extents: [0; 15], rank: extents.len() };
        shape.extents[..extents.len()].copy_from_slice(extents);
        let (api, buffer) = (self.api, NvteBasicTensor { data, data_type, shape });

        // SAFETY: `tensor` is a live handle and `buffer` is a complete `NVTEBasicTensor`. The library copies it.
        TransformerEngine::guard(|| unsafe {
            (api.set_tensor_parameter)(tensor, parameter, (&raw const buffer).cast(), size_of::<NvteBasicTensor>())
        })
    }

    /// Creates the description of a tensor that is not quantized.
    fn plain(&mut self, data: *mut c_void, data_type: c_int, extents: &[usize]) -> Result<*mut NvteTensor, FfiError> {
        let tensor = self.tensor(SCALING_NONE)?;
        self.set(tensor, PARAMETER_ROWWISE_DATA, data, data_type, extents)?;
        Ok(tensor)
    }

    /// Creates the description of an NVFP4 matrix `[rows, columns]` from its packed elements and block scales.
    /// With `tiled`, the scales are in the order in which cuBLASLt reads them.
    fn quantized(
        &mut self,
        rows: usize,
        columns: usize,
        elements: *mut c_void,
        scales: *mut c_void,
        tiled: bool,
    ) -> Result<*mut NvteTensor, FfiError> {
        let tensor = self.tensor(SCALING_NVFP4)?;
        self.set(tensor, PARAMETER_ROWWISE_DATA, elements, DATA_TYPE_FLOAT4_E2M1, &[rows, columns])?;
        let scale_extents = [rows.next_multiple_of(TILE_ROWS), columns / 16];
        self.set(tensor, PARAMETER_ROWWISE_SCALES, scales, DATA_TYPE_FLOAT8_E4M3, &scale_extents)?;
        if tiled {
            self.flag(tensor)?;
        }
        Ok(tensor)
    }

    /// Adds the transposed elements and their block scales to the description of an NVFP4 matrix
    /// `[rows, columns]`.
    fn with_transpose(
        &self,
        tensor: *mut NvteTensor,
        rows: usize,
        columns: usize,
        elements: *mut c_void,
        scales: *mut c_void,
    ) -> Result<(), FfiError> {
        self.set(tensor, PARAMETER_COLUMNWISE_DATA, elements, DATA_TYPE_FLOAT4_E2M1, &[columns, rows])?;
        let scale_extents = [columns.next_multiple_of(TILE_ROWS), rows / 16];
        self.set(tensor, PARAMETER_COLUMNWISE_SCALES, scales, DATA_TYPE_FLOAT8_E4M3, &scale_extents)
    }

    /// Declares that the block scales of `tensor` are in the order in which cuBLASLt reads them.
    fn flag(&self, tensor: *mut NvteTensor) -> Result<(), FfiError> {
        let (api, tiled) = (self.api, true);

        // SAFETY: `tensor` is a live handle and the parameter is one `bool`.
        TransformerEngine::guard(|| unsafe {
            (api.set_tensor_parameter)(tensor, PARAMETER_TILED_SCALES, (&raw const tiled).cast(), size_of::<bool>())
        })
    }

    /// Creates quantization settings. With `tiles`, one scale serves a square of 16 rows and 16 columns. `state`
    /// is the description of the random state of stochastic rounding, which selects that rounding.
    fn quantization(
        &mut self,
        tiles: bool,
        state: Option<*mut NvteTensor>,
    ) -> Result<*mut NvteQuantizationConfiguration, FfiError> {
        let (api, stochastic) = (self.api, state.is_some());
        let mut quantization = ptr::null_mut();

        // SAFETY: The entry point returns a new handle.
        TransformerEngine::guard(|| quantization = unsafe { (api.create_quantization)() })?;
        if quantization.is_null() {
            return Err(FfiError::internal("Transformer Engine returned no quantization configuration"));
        }
        self.quantization = quantization;

        let set = |attribute, value: *const c_void, size| {
            // SAFETY: `value` points to `size` readable bytes of the type that the attribute requires.
            TransformerEngine::guard(|| unsafe {
                (api.set_quantization_attribute)(quantization, attribute, value, size)
            })
        };
        set(QUANTIZATION_SQUARE_TILES, (&raw const tiles).cast(), size_of::<bool>())?;
        set(QUANTIZATION_STOCHASTIC_ROUNDING, (&raw const stochastic).cast(), size_of::<bool>())?;
        if let Some(state) = state {
            set(QUANTIZATION_RANDOM_STATE, (&raw const state).cast(), size_of::<*mut NvteTensor>())?;
        }
        Ok(quantization)
    }
}

impl Drop for Handles<'_> {
    fn drop(&mut self) {
        let api = self.api;

        // The configuration can refer to the random state tensor. Release it first, then attempt every tensor
        // even if the library fails to release one of the handles.
        if !self.quantization.is_null() {
            // SAFETY: The configuration belongs to this library and its tensors are still live.
            if let Err(error) = TransformerEngine::guard(|| unsafe { (api.destroy_quantization)(self.quantization) }) {
                Error::integration(error).record_cleanup_error();
            }
        }

        for &tensor in &self.tensors {
            // SAFETY: Each tensor belongs to this library and is released once.
            if let Err(error) = TransformerEngine::guard(|| unsafe { (api.destroy_tensor)(tensor) }) {
                Error::integration(error).record_cleanup_error();
            }
        }
    }
}

/// Returns the library of the session and the stream of the invocation.
fn invocation<'o>(frame: &FfiCallFrame<'o>) -> Result<(&'o TransformerEngine, *mut CUstream_st), FfiError> {
    let (context, data) = frame.session_runtime_data(RUNTIME_TYPE_ID, "Transformer Engine")?;

    // SAFETY: The invocation retains the state that the Transformer Engine runtime registered under this type ID.
    let api = unsafe { &*data.cast::<TransformerEngine>() };

    // SAFETY: These handlers are registered only for CUDA. XLA retains its context and stream through completion.
    let (stream, _) = unsafe { invocation_stream(&context, &api.driver) }?;

    Ok((api, stream))
}

/// Returns the address of input `index` after checking its element type and shape.
fn input(
    frame: &FfiCallFrame<'_>,
    index: usize,
    element_type: FfiBufferType,
    extents: &[usize],
) -> Result<*mut c_void, FfiError> {
    let FfiInput::Buffer { buffer } = frame.input(index)?;
    address(&buffer, element_type, extents)
}

/// Returns the address of output `index` after checking its element type and shape.
fn output(
    frame: &FfiCallFrame<'_>,
    index: usize,
    element_type: FfiBufferType,
    extents: &[usize],
) -> Result<*mut c_void, FfiError> {
    let FfiOutput::Buffer { buffer } = frame.output(index)?;
    address(&buffer, element_type, extents)
}

/// Returns the device address of `buffer` after checking its element type and shape.
fn address(buffer: &FfiBuffer<'_>, element_type: FfiBufferType, extents: &[usize]) -> Result<*mut c_void, FfiError> {
    buffer.validate_type_and_shape(element_type, extents, "Transformer Engine")?;

    // SAFETY: Only the address is read. XLA keeps the allocation live through the work on its stream.
    let data = unsafe { buffer.data() };
    if data.is_null() {
        return Err(FfiError::invalid_argument("Transformer Engine requires device buffers"));
    }
    Ok(data)
}

/// Checks the matrix dimensions shared by staging and the handlers. Both orientations use whole scale tiles.
fn matrix_shape<E: Copy + TryInto<usize>>(shape: &[E]) -> Option<(usize, usize)> {
    let &[batch, rows, columns] = shape else { return None };
    let [Ok(1), Ok(rows), Ok(columns)] = [batch, rows, columns].map(TryInto::try_into) else { return None };

    // The input in `bf16` bounds the size of each packed matrix and its scale tiles.
    rows.checked_mul(columns)?.checked_mul(DataType::BF16.bit_width() / 8)?;
    (rows > 0 && columns > 0 && rows.is_multiple_of(TILE_ROWS) && columns.is_multiple_of(TILE_ROWS))
        .then_some((rows, columns))
}

/// Returns the address and dimensions of the matrix at the first input of `frame`.
fn matrix(frame: &FfiCallFrame<'_>) -> Result<(*mut c_void, usize, usize), FfiError> {
    let FfiInput::Buffer { buffer } = frame.input(0)?;
    let (rows, columns) = matrix_shape(buffer.dimensions()).ok_or_else(|| {
        FfiError::invalid_argument("Transformer Engine requires one matrix with multiples of 128 rows and columns")
    })?;
    let data = address(&buffer, FfiBufferType::BF16, &[1, rows, columns])?;
    Ok((data, rows, columns))
}

/// Enqueues the quantization of a [`PAIR_CUSTOM_CALL_TARGET`] call on the invocation's stream.
fn execute_pair(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let (api, stream) = invocation(frame)?;
    if !matches!(frame.input_count(), 2 | 3) || frame.output_count() != 6 {
        return Err(FfiError::invalid_argument("Transformer Engine pair requires two or three inputs and six outputs"));
    }

    let (matrix, rows, columns) = matrix(frame)?;
    let transform = input(frame, 1, FfiBufferType::BF16, &[16, 16])?;
    let state = if frame.input_count() == 3 { Some(input(frame, 2, FfiBufferType::U64, &[2])?) } else { None };

    let elements = output(frame, 0, FfiBufferType::U8, &[1, rows, columns / 2])?;
    let scales = output(frame, 1, FfiBufferType::U8, &[tiled_scale_count(rows, columns)])?;
    let transposed = output(frame, 2, FfiBufferType::U8, &[1, columns, rows / 2])?;
    let transposed_scales = output(frame, 3, FfiBufferType::U8, &[tiled_scale_count(columns, rows)])?;
    let maximum = output(frame, 4, FfiBufferType::F32, &[])?;
    let transformed_maximum = output(frame, 5, FfiBufferType::F32, &[])?;

    // Exclude concurrent calls into the library until all handles of this invocation have been released.
    let _serialized = CALLS.lock().unwrap_or_else(PoisonError::into_inner);
    let mut handles = Handles::new(api, 4);
    let matrix = handles.plain(matrix, DATA_TYPE_BFLOAT16, &[rows, columns])?;
    let transform = handles.plain(transform, DATA_TYPE_BFLOAT16, &[16, 16])?;
    let quantized = handles.quantized(rows, columns, elements, scales, true)?;
    handles.with_transpose(quantized, rows, columns, transposed, transposed_scales)?;
    handles.set(quantized, PARAMETER_MAXIMUM, maximum, DATA_TYPE_FLOAT32, &[1])?;
    handles.set(quantized, PARAMETER_COLUMNWISE_MAXIMUM, transformed_maximum, DATA_TYPE_FLOAT32, &[1])?;
    let state = state.map(|state| handles.plain(state, DATA_TYPE_INT64, &[2])).transpose()?;
    let quantization = handles.quantization(false, state)?;

    // The rows keep their order and the columns use the signed transform.
    // SAFETY: The current context owns the stream. XLA retains the input and both maximum buffers through completion.
    TransformerEngine::guard(|| unsafe { (api.transform_maxima)(matrix, quantized, 0, SIGN_MASK, stream) })?;

    // SAFETY: All handles describe validated buffers. The same stream orders the reads after both maximum writes.
    TransformerEngine::guard(|| unsafe {
        (api.quantize_with_transform)(matrix, quantized, transform, quantization, stream)
    })
}

/// Enqueues the quantization of a [`ROWS_CUSTOM_CALL_TARGET`] or, with `tiles`, a [`TILES_CUSTOM_CALL_TARGET`]
/// call on the invocation's stream. Both round to the nearest code. A call with four outputs also writes the
/// transpose of the quantized tiles.
fn execute_quantize(frame: &FfiCallFrame<'_>, tiles: bool) -> Result<(), FfiError> {
    let (api, stream) = invocation(frame)?;
    let with_transpose = tiles && frame.output_count() == 4;
    if frame.input_count() != 2 || (frame.output_count() != 2 && !with_transpose) {
        return Err(FfiError::invalid_argument(
            "Transformer Engine quantization requires two inputs and two outputs, or four outputs for tiles",
        ));
    }

    let (matrix, rows, columns) = matrix(frame)?;
    let maximum = input(frame, 1, FfiBufferType::F32, &[1])?;

    let elements = output(frame, 0, FfiBufferType::U8, &[1, rows, columns / 2])?;
    let scales = output(frame, 1, FfiBufferType::U8, &[1, rows, columns / 16])?;
    let transposed = if with_transpose {
        let elements = output(frame, 2, FfiBufferType::U8, &[1, columns, rows / 2])?;
        Some((elements, output(frame, 3, FfiBufferType::U8, &[1, columns, rows / 16])?))
    } else {
        None
    };

    // Exclude concurrent calls into the library until all handles of this invocation have been released.
    let _serialized = CALLS.lock().unwrap_or_else(PoisonError::into_inner);
    let mut handles = Handles::new(api, 2);
    let matrix = handles.plain(matrix, DATA_TYPE_BFLOAT16, &[rows, columns])?;
    let quantized = handles.quantized(rows, columns, elements, scales, false)?;

    // The library only reads the maximum. Both orientations of the tiles share it.
    handles.set(quantized, PARAMETER_MAXIMUM, maximum, DATA_TYPE_FLOAT32, &[1])?;
    if let Some((elements, scales)) = transposed {
        handles.with_transpose(quantized, rows, columns, elements, scales)?;
        handles.set(quantized, PARAMETER_COLUMNWISE_MAXIMUM, maximum, DATA_TYPE_FLOAT32, &[1])?;
    }
    let quantization = handles.quantization(tiles, None)?;

    // SAFETY: The CUDA context of the invocation is current. Every handle is live and describes a validated buffer
    // that XLA keeps live through the work on `stream`.
    TransformerEngine::guard(|| unsafe { (api.quantize)(matrix, quantized, quantization, stream) })
}

/// Declares the typed XLA FFI entry point `$handler` of the calls that `$execute` enqueues.
macro_rules! handler {
    ($handler:ident, $execute:expr, $target:ident) => {
        #[doc = concat!("Typed XLA FFI entry point of [`", stringify!($target), "`].")]
        ///
        /// # Safety
        ///
        /// `frame` must be a valid pointer to an XLA-owned [`XLA_FFI_CallFrame`] for the duration of this callback,
        /// as required by [`FfiHandler::dispatch`] and [`FfiCallFrame::from_c_api`].
        unsafe extern "C" fn $handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA supplies a call frame that outlives this invocation.
            unsafe {
                FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |frame| match frame.stage() {
                    FfiExecutionStage::Execution => $execute(frame),
                    _ => Ok(()),
                })
            }
        }
    };
}

handler!(pair_handler, execute_pair, PAIR_CUSTOM_CALL_TARGET);
handler!(rows_handler, |frame| execute_quantize(frame, false), ROWS_CUSTOM_CALL_TARGET);
handler!(tiles_handler, |frame| execute_quantize(frame, true), TILES_CUSTOM_CALL_TARGET);

/// Returns the [`RuntimeProvider`] of the Transformer Engine runtime (i.e., `ryft.cuda.transformer-engine`), which
/// executes the calls that a [`TransformerEngineQuantizer`] stages. Creating it loads nothing.
///
/// Add the provider to the session's runtime extensions with
/// [`RuntimeExtensions::with_provider`](ryft_xla::RuntimeExtensions::with_provider). A session initializes the
/// runtime when a program first requires it. The provider then rejects a client whose platform is not CUDA, loads
/// the library at `library`, resolves the entry points that the calls use and registers their handlers with the
/// PJRT plugin. The contract of this runtime uses the C API of Transformer Engine 2.22. The library stays loaded
/// for the rest of the process. NVRTC must be on the library search path, because Transformer Engine uses it without
/// naming it as a dependency. The handlers reject streams outside the current CUDA context and streams undergoing
/// capture. Call [`Error::take_cleanup_errors`] to observe any failure to release a library handle.
///
/// # Parameters
///
///   - `library`: Path of `libtransformer_engine.so`, which the Python package of Transformer Engine installs.
///
/// # Safety
///
/// The caller must trust the library at `library`, which runs native code in the process, and it must implement
/// the C API of Transformer Engine 2.22. The caller must also control every program submitted by every session
/// that uses this provider, and exclude graph capture on the device contexts while such programs execute.
pub unsafe fn transformer_engine_runtime_provider(library: impl Into<PathBuf>) -> Arc<dyn RuntimeProvider> {
    Arc::new(TransformerEngineRuntimeProvider { library: library.into() })
}

/// Loads a Transformer Engine library for a selected PJRT client.
struct TransformerEngineRuntimeProvider {
    /// Path of the library.
    library: PathBuf,
}

impl RuntimeProvider for TransformerEngineRuntimeProvider {
    fn identifier(&self) -> &str {
        TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, XlaError> {
        if requirement.identifier() != self.identifier() {
            return Err(RuntimeError::InvalidRequirement {
                reason: format!("expected runtime extension `{}`", self.identifier()),
            }
            .into());
        }
        if requirement.abi_version() != ABI_VERSION {
            return Err(RuntimeError::UnsupportedVersion {
                identifier: self.identifier().to_owned(),
                version: requirement.abi_version(),
            }
            .into());
        }
        let platform = client.platform_name()?;
        if !platform.eq_ignore_ascii_case("cuda") {
            return Err(RuntimeError::UnsupportedPlatform {
                identifier: self.identifier().to_owned(),
                platform: platform.into_owned(),
            }
            .into());
        }

        let version = CudaVersion::new(client.cuda_version()?.major(), 0)?;
        let api = Arc::new(TransformerEngine::load(&self.library, version)?);

        client.register_ffi_type(RUNTIME_TYPE_NAME, RUNTIME_TYPE_ID, FfiTypeInformation::new(None))?;

        let handlers: [(&str, XLA_FFI_Handler); 3] = [
            (PAIR_CUSTOM_CALL_TARGET, pair_handler),
            (ROWS_CUSTOM_CALL_TARGET, rows_handler),
            (TILES_CUSTOM_CALL_TARGET, tiles_handler),
        ];
        for (target, handler) in handlers {
            client.register_ffi_handler(target, "CUDA", FfiHandler::from(handler), FfiHandlerTraits::NONE)?;
        }

        Ok(Arc::new(TransformerEngineRuntime { client, api }))
    }
}

/// Session extension that shares its library with each prepared invocation.
struct TransformerEngineRuntime {
    /// PJRT client for which the provider registered the handlers.
    client: &'static Client<'static>,

    /// Stable allocation that the handlers borrow through [`RUNTIME_TYPE_ID`].
    api: Arc<TransformerEngine>,
}

impl RuntimeExtension for TransformerEngineRuntime {
    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), XlaError> {
        if !ptr::eq(self.client, resources.client()) {
            return Err(RuntimeError::InvalidConfiguration {
                identifier: TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER.into(),
                reason: "runtime was initialized for another PJRT client".into(),
            }
            .into());
        }
        let data = Arc::as_ptr(&self.api).cast_mut().cast();
        resources.retain(Arc::clone(&self.api));

        // SAFETY: The invocation owns a strong reference through completion. Handlers borrow the entry points
        // under `RUNTIME_TYPE_ID` and serialize their calls.
        unsafe { resources.add_ffi_user_data(FfiUserData::new(RUNTIME_TYPE_ID, data)) }
    }
}

/// Quantizes the inputs of a block-scaled dot product with the NVFP4 recipe of NVIDIA Transformer Engine and
/// contracts them with cuBLASLt. Activations and gradients use 16-element blocks by rows and, after the signed
/// Hadamard transform, by columns. Gradients round stochastically. Weights round to `bf16` before computing their
/// maximum, including across devices when gathering weights. Both orientations use that maximum and round to the
/// nearest code in square tiles of 16 rows and 16 columns. A supplied global scale remains unchanged.
///
/// Use the quantizer with [`ryft_core::BlockScaledDotConfiguration::nvfp4_training`] and
/// [`ryft_core::BlockScaledDotConfiguration::with_quantizer`] on a session with both
/// [`transformer_engine_runtime_provider`], which quantizes, and the
/// [CUDA runtime provider](crate::xla::runtime_provider), which contracts. The codes and block scales are those of
/// the library and differ from the portable implementation, so the recipe is part of the numerical policy of a
/// training run. Record it with the run and keep it when restarting from a checkpoint. The quantizer returns an
/// error instead of using the portable implementation when the library cannot serve a request. It requires `nvfp4`
/// blocks, `bf16` activations and gradients, `bf16` or `f32` weights, whole device matrices whose rows and columns
/// are multiples of 128, and a `ThreeFry` state. When packing both orientations together, the state may vary
/// only along manual axes on which the matrix already varies. This preserves the placement of the maxima and block
/// scales independently of the seed.
///
/// The stochastic rounding of one matrix reads the two words of the state that the product receives for it as
/// the seed and the offset of the library's Philox generator. Both orientations share this state. Equal states
/// replay equal codes, and nothing in the process retains random state between calls.
///
/// ```no_run
/// # use ryft_core::{BlockScaledDotConfiguration, DataType, DotDimensionNumbers};
/// # use ryft_cuda::xla::{TransformerEngineQuantizer, runtime_provider, transformer_engine_runtime_provider};
/// # use ryft_pjrt::Client;
/// # use ryft_xla::{Error, RuntimeExtensions, Session};
/// # unsafe fn session(client: &'static Client<'static>) -> Result<Session, Error> {
///
/// // SAFETY: The caller trusts this library and controls every submitted program.
/// let engine = unsafe { transformer_engine_runtime_provider("/opt/te/libtransformer_engine.so") };
///
/// // SAFETY: The caller submits no kernel images and excludes graph capture.
/// let cuda = unsafe { runtime_provider() };
///
/// let extensions = RuntimeExtensions::new().with_provider(engine)?.with_provider(cuda)?;
/// let session = Session::builder().client(client).runtime_extensions(extensions).build()?;
///
/// let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
///
/// // The output determines the type of the incoming gradient, which the library requires to be `bf16`.
/// let configuration = BlockScaledDotConfiguration::nvfp4_training(dimensions)
///     .with_accumulation_type(DataType::BF16)
///     .with_quantizer(TransformerEngineQuantizer::new());
///
/// # let _ = configuration;
/// # Ok(session)
/// # }
/// ```
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TransformerEngineQuantizer {
    /// Reserves the construction of this type for [`Self::new`].
    _private: (),
}

impl TransformerEngineQuantizer {
    /// Creates a quantizer for the recipe of Transformer Engine.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the rows and columns of `ty` if the library can quantize a matrix of this type.
    fn matrix(ty: &ArrayType, data_types: &[DataType]) -> Option<(usize, usize)> {
        if !is_whole_device_array(ty) || !data_types.contains(&ty.data_type()) {
            return None;
        }

        matrix_shape(&ty.static_dimensions()?)
    }

    /// Stages `target` with `outputs` and the requirement of the Transformer Engine runtime.
    fn call(target: &str, outputs: Vec<ArrayType>, inputs: &[&Tracer]) -> Result<Vec<Tracer>, ProgramError> {
        let requirement = RuntimeRequirement::new(TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER, ABI_VERSION)
            .map_err(ProgramError::custom)?;
        let operation = CustomCallOperation::new(target, outputs)
            .with_runtime_requirements([requirement])
            .map_err(ProgramError::custom)?;
        Tracer::custom_call(&operation, inputs.iter().copied())
    }

    /// Stages the quantization of `input` to the nearest codes by rows or, with `tiles`, in square tiles. Returns
    /// the packed bytes, the block scales `[1, rows, columns / 16]` and, with `transposed`, the packed bytes of the
    /// transpose.
    fn nearest(
        input: &Tracer,
        format: BlockScaleFormat,
        global_scale: BlockGlobalScale<'_, Tracer>,
        tiles: bool,
        transposed: bool,
    ) -> Result<(usize, usize, Vec<Tracer>), ProgramError> {
        let scale_type = global_scale.scale().r#type().into_owned();
        let supported_scale = is_whole_device_array(&scale_type)
            && scale_type.rank() == 0
            && scale_type.data_type() == DataType::F32
            && global_scale.maximum().is_none_or(|maximum| *maximum.r#type() == scale_type);
        let input_type = input.r#type().into_owned();

        let Some((rows, columns)) =
            Self::matrix(&input_type, &[DataType::BF16, DataType::F32]).filter(|_| supported_scale)
        else {
            return Err(Self::unsupported("this matrix with nearest rounding"));
        };

        if format != BlockScaleFormat::nvfp4() {
            return Err(Self::unsupported("this block format"));
        }

        let sharding = pack_sharding(&[input_type, scale_type], None)?;
        let input = input.convert_element_type(DataType::BF16)?;

        // Reconstructing the maximum from a rounded scale can move a value across a rounding boundary. Even a matrix
        // of zeros has a positive scale. Use the measured maximum whenever the caller computed one.
        let maximum = match global_scale {
            BlockGlobalScale::Provided(scale) => {
                let largest = input.domain().fill(&ArrayType::scalar(DataType::F32), 6.0f64 * 448.0)?;
                scale.mul(&largest)?
            }
            BlockGlobalScale::Current { maximum, .. } => maximum.clone(),
        };
        let maximum = maximum.reshape([1])?;

        let bytes = |extents: [usize; 3]| ArrayType::new_static(DataType::U8, extents);
        let mut outputs = vec![bytes([1, rows, columns / 2]), bytes([1, rows, columns / 16])];
        if transposed {
            outputs.extend([bytes([1, columns, rows / 2]), bytes([1, columns, rows / 16])]);
        }
        let outputs = replicated_outputs(outputs, sharding.as_ref())?;
        let target = if tiles { TILES_CUSTOM_CALL_TARGET } else { ROWS_CUSTOM_CALL_TARGET };
        Ok((rows, columns, Self::call(target, outputs, &[&input, &maximum])?))
    }

    /// Returns the error of a request that the library cannot serve.
    fn unsupported(request: &str) -> ProgramError {
        TypeError::invalid(format!(
            "`TransformerEngineQuantizer` cannot quantize {request}: it requires `nvfp4` blocks, whole device \
             matrices whose rows and columns are multiples of 128, `bf16` activations and gradients, `bf16` or `f32` \
             weights, and a `ThreeFry` state",
        ))
        .into()
    }
}

/// Unpacks the innermost pairs of packed NVFP4 bytes as the elements of the matrix `[1, rows, columns]`.
fn elements(bytes: &Tracer, rows: usize, columns: usize) -> Result<Tracer, ProgramError> {
    bytes.bitcast_element_type(DataType::F4E2M1FN)?.reshape([1, rows, columns])
}

/// Returns one scale per square tile from block scales `[1, rows, columns / 16]` whose 16 rows of a tile repeat
/// its scale.
fn tile_scales_of(scales: &Tracer, rows: usize, columns: usize) -> Result<Tracer, ProgramError> {
    scales.slice(&[0, 0, 0], &[1, rows, columns / 16], &[1, 16, 1])
}

/// Stages the matrix of the signed Hadamard transform of 16 elements in `bf16`. Row `i` of the Sylvester matrix
/// is negated when bit `i` of [`SIGN_MASK`] is set, and every element is divided by four.
fn transform(domain: &<Tracer as Value>::Domain) -> Result<Tracer, ProgramError> {
    let fill = |rows: usize, columns: usize, value: f64| {
        domain.fill(&ArrayType::new_static(DataType::F32, [rows, columns]), value)
    };
    let mut matrix = fill(1, 1, 0.25)?;
    for size in [1, 2, 4, 8] {
        let negated = matrix.mul(&fill(size, size, -1.0)?)?;
        let upper = Tracer::concatenate(&[matrix.clone(), matrix.clone()], 1)?;
        let lower = Tracer::concatenate(&[matrix, negated], 1)?;
        matrix = Tracer::concatenate(&[upper, lower], 0)?;
    }
    let signs = (0..16)
        .map(|row| fill(1, 16, if SIGN_MASK >> row & 1 == 1 { -1.0 } else { 1.0 }))
        .collect::<Result<Vec<_>, _>>()?;
    matrix.mul(&Tracer::concatenate(&signs, 0)?)?.convert_element_type(DataType::BF16)
}

impl BlockQuantizer<Tracer> for TransformerEngineQuantizer {
    fn prepare_rhs(&self, input: Tracer, format: BlockScaleFormat) -> Result<Tracer, ProgramError> {
        if format != BlockScaleFormat::nvfp4() || input.r#type().data_type() != DataType::F32 {
            return Err(Self::unsupported("these weights"));
        }

        // Keep the `f32` exponent and round to the seven explicit mantissa bits of `bf16`. The maximum reduction can
        // consume the rounded values directly, including before a reduction across devices.
        input.reduce_precision(8, 7)
    }

    fn quantize(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        block_axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, Tracer>>,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<(Tracer, Tracer)>, ProgramError> {
        // The recipe rounds stochastically only together with the Hadamard transform.
        let (tiles, Some(global_scale), None) = (block_axes == [1, 2], global_scale, state) else {
            return Err(Self::unsupported("this matrix alone with stochastic rounding or without a global scale"));
        };
        if !tiles && block_axes != [2] {
            return Err(Self::unsupported("blocks along the rows of a matrix without its Hadamard transform"));
        }
        let (rows, columns, outputs) = Self::nearest(input, format, global_scale, tiles, false)?;
        let [packed, scales]: [Tracer; 2] = outputs.try_into().unwrap();
        let scales = if tiles { tile_scales_of(&scales, rows, columns)? } else { scales };
        Ok(Some((elements(&packed, rows, columns)?, scales.bitcast_element_type(DataType::F8E4M3FN)?)))
    }

    fn quantize_with_hadamard(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        state: Option<&RandomState<Tracer>>,
    ) -> Result<Option<[BlockQuantizedValue<Tracer>; 2]>, ProgramError> {
        let ty = input.r#type().into_owned();
        let state = state.map(RandomState::value);
        let state_type = state.map(|state| state.r#type().into_owned());
        let supported_state = state_type.as_ref().is_none_or(|ty| {
            is_whole_device_array(ty) && RandomAlgorithm::from_state_type(ty) == Ok(RandomAlgorithm::ThreeFry)
        });
        let Some((rows, columns)) = Self::matrix(&ty, &[DataType::BF16]).filter(|_| supported_state) else {
            return Err(Self::unsupported("this matrix together with its Hadamard transform"));
        };
        if format != BlockScaleFormat::nvfp4() {
            return Err(Self::unsupported("this block format"));
        }

        let sharding = pack_sharding(&[ty], state_type.as_ref())?;
        let transform = transform(&input.domain())?;
        let mut inputs = vec![input, &transform];
        inputs.extend(state);
        let bytes = |extents: &[usize]| ArrayType::new_static(DataType::U8, extents.to_vec());
        let scalar = ArrayType::scalar(DataType::F32);
        let outputs = vec![
            bytes(&[1, rows, columns / 2]),
            bytes(&[tiled_scale_count(rows, columns)]),
            bytes(&[1, columns, rows / 2]),
            bytes(&[tiled_scale_count(columns, rows)]),
            scalar.clone(),
            scalar,
        ];
        let outputs = replicated_outputs(outputs, sharding.as_ref())?;
        let [packed, scales, transposed, transposed_scales, maximum, transformed_maximum]: [Tracer; 6] =
            Self::call(PAIR_CUSTOM_CALL_TARGET, outputs, &inputs)?.try_into().unwrap();

        // The library writes the scales in the order of the matrix product. A product that reads them in that
        // order uses them without a copy.
        let scales = untile_scales(&scales.bitcast_element_type(DataType::F8E4M3FN)?, rows, columns / 16)?;
        let transposed_scales =
            untile_scales(&transposed_scales.bitcast_element_type(DataType::F8E4M3FN)?, columns, rows / 16)?;
        Ok(Some([
            BlockQuantizedValue::new(elements(&packed, rows, columns)?, scales)
                .with_global_scale(format.current_scale(&maximum)?),
            BlockQuantizedValue::new(elements(&transposed, columns, rows)?, transposed_scales)
                .with_global_scale(format.current_scale(&transformed_maximum)?),
        ]))
    }

    fn quantize_with_transpose(
        &self,
        input: &Tracer,
        format: BlockScaleFormat,
        global_scale: BlockGlobalScale<'_, Tracer>,
    ) -> Result<Option<(Tracer, Tracer, Tracer)>, ProgramError> {
        let (rows, columns, outputs) = Self::nearest(input, format, global_scale, true, true)?;
        let [packed, scales, transposed, _]: [Tracer; 4] = outputs.try_into().unwrap();
        let scales = tile_scales_of(&scales, rows, columns)?.bitcast_element_type(DataType::F8E4M3FN)?;
        Ok(Some((elements(&packed, rows, columns)?, scales, elements(&transposed, columns, rows)?)))
    }

    fn scaled_dot(
        &self,
        lhs: &BlockQuantizedValue<Tracer>,
        rhs: &BlockQuantizedValue<Tracer>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
        data_type: DataType,
    ) -> Result<Option<Tracer>, ProgramError> {
        // The library's own product calls cuBLASLt through a handle that it keeps per thread. The direct call
        // computes the same result without that state.
        scaled_matmul(lhs, rhs, dimensions, accumulation_type, data_type)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-13")]
    use std::{env, thread};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Abs, Array, BlockScaledDotConfiguration, LogicalMesh, MeshAxis, MeshAxisType, ParameterProjection,
        ProjectedContext, Reduce, ReductionKind, Sharding, ShardingDimension, StagedFunction, block_scaled_dot,
        composite, differentiate_in_parent_at,
    };
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, Platform, RuntimeExtensions, Session, Type, Value as XlaValue,
    };

    #[cfg(feature = "cuda-13")]
    use ryft_core::CompilationCacheDomain;

    use crate::xla::CUDA_KERNEL_CUSTOM_CALL_TARGET;

    #[cfg(feature = "cuda-13")]
    use crate::xla::runtime_provider;
    #[cfg(feature = "cuda-13")]
    use crate::xla::tests::cuda_client;

    use super::*;

    unsafe extern "C-unwind" {
        fn ryft_transformer_engine_test_call(fail: bool);
    }

    /// Stages a projection that returns the packed weights, both forward products and the input gradient. Staging
    /// on the CPU checks the custom differentiation rule even when the Transformer Engine library is unavailable.
    fn stage_projection(session: &Session) -> Result<StagedFunction<Session, Vec<Type>, Vec<Type>>, XlaError> {
        let types = [
            ArrayType::new_static(DataType::BF16, [1, 128, 256]),
            ArrayType::new_static(DataType::F32, [1, 384, 256]),
            ArrayType::new_static(DataType::BF16, [1, 128, 384]),
            RandomAlgorithm::ThreeFry.state_type(),
        ];
        StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let [input, weights, seed, state]: [_; 4] =
                    arguments.project_parameters::<ArrayType>()?.try_into().unwrap();
                let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                let configuration = BlockScaledDotConfiguration::nvfp4_training(dimensions)
                    .with_accumulation_type(DataType::BF16)
                    .with_quantizer(TransformerEngineQuantizer::new());
                let product = block_scaled_dot::<ProjectedContext<Session, ArrayType>>(configuration)?;
                let forward = product.call(
                    input.clone(),
                    weights.clone(),
                    None,
                    None,
                    None,
                    Some(RandomState::new(state.clone())),
                )?;
                let (primal, pullback) =
                    differentiate_in_parent_at((input, weights.clone(), state)).vjp(|(input, weights, state)| {
                        product.call(input, weights, None, None, None, Some(RandomState::new(state)))
                    })?;
                let (gradient, _, _) = pullback.apply_materialized(seed)?;

                let pack = composite(|weights: Tracer| {
                    let quantizer = TransformerEngineQuantizer::new();
                    let format = BlockScaleFormat::nvfp4();
                    let weights = quantizer.prepare_rhs(weights, format)?;
                    let maximum = weights.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
                    let scale = format.current_scale(&maximum)?;
                    let current = BlockGlobalScale::Current { scale: &scale, maximum: &maximum };
                    let (elements, scales, transposed) =
                        quantizer.quantize_with_transpose(&weights, format, current)?.unwrap();
                    Ok(vec![
                        elements.reshape([384, 128, 2])?.bitcast_element_type(DataType::U8)?,
                        scales.bitcast_element_type(DataType::U8)?,
                        transposed.reshape([256, 192, 2])?.bitcast_element_type(DataType::U8)?,
                        scale,
                    ])
                });
                let mut outputs = pack.call(weights)?;
                outputs.extend([forward, primal, gradient]);
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )
    }

    #[test]
    fn test_transformer_engine_load() {
        let missing = PathBuf::from("/nonexistent/libtransformer_engine.so");
        assert!(matches!(
            TransformerEngine::load(&missing, CudaVersion::CUDA_13_0),
            Err(RuntimeError::InvalidConfiguration { identifier, reason })
                if identifier == TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER
                    && reason.starts_with("failed to load `/nonexistent/libtransformer_engine.so`"),
        ));

        // A library without the C API of Transformer Engine 2.22 names the first entry point that it lacks.
        #[cfg(target_os = "linux")]
        assert!(matches!(
            TransformerEngine::load(&PathBuf::from("libm.so.6"), CudaVersion::CUDA_13_0),
            Err(RuntimeError::InvalidConfiguration { identifier, reason })
                if identifier == TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER
                    && reason.starts_with("`libm.so.6` lacks `nvte_create_tensor`"),
        ));
    }

    #[test]
    fn test_transformer_engine_guard() {
        // SAFETY: The test entry point takes no pointers. Its exception unwinds only to the C++ guard.
        let failure = TransformerEngine::guard(|| unsafe { ryft_transformer_engine_test_call(true) });
        assert!(matches!(
            failure,
            Err(FfiError::Internal { message, .. }) if message == "Transformer Engine failed: test failure",
        ));

        // SAFETY: The same entry point returns normally on this call.
        assert_eq!(TransformerEngine::guard(|| unsafe { ryft_transformer_engine_test_call(false) }), Ok(()));
    }

    #[test]
    fn test_matrix_shape() {
        assert_eq!(matrix_shape(&[1i64, 128, 384]), Some((128, 384)));
        assert_eq!(matrix_shape(&[1i64, -128, 384]), None);
        assert_eq!(matrix_shape(&[1i64, 128, 0]), None);
        assert_eq!(matrix_shape(&[2i64, 128, 384]), None);
        assert_eq!(matrix_shape(&[1i64, 128, i64::MAX - 127]), None);
    }

    #[test]
    fn test_transformer_engine_runtime_provider() -> Result<(), XlaError> {
        // SAFETY: This test loads no library. Every initialization below fails before the provider loads one.
        let provider = unsafe { transformer_engine_runtime_provider("/nonexistent/libtransformer_engine.so") };
        assert_eq!(provider.identifier(), TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER);
        let extensions = RuntimeExtensions::new().with_provider(provider.clone())?;
        assert!(extensions.identifiers().any(|identifier| identifier == TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER));

        let client = Platform::Cpu.client(None)?;
        let requirement = RuntimeRequirement::new(TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER, ABI_VERSION)?;
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(XlaError::Runtime(RuntimeError::UnsupportedPlatform { identifier, platform }))
                if identifier == TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER && platform == "cpu",
        ));
        let newer = RuntimeRequirement::new(TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER, ABI_VERSION + 1)?;
        assert!(matches!(
            provider.initialize(client, &newer),
            Err(XlaError::Runtime(RuntimeError::UnsupportedVersion { identifier, version }))
                if identifier == TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER && version == ABI_VERSION + 1,
        ));
        let other = RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert!(matches!(
            provider.initialize(client, &other),
            Err(XlaError::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "expected runtime extension `ryft.cuda.transformer-engine`",
        ));
        Ok(())
    }

    #[test]
    fn test_transformer_engine_quantizer_prepare_rhs() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let weights = ArrayType::new_static(DataType::F32, [1, 1, 4]);
        let staged = StagedFunction::<Session, Type, (Type, Type)>::stage(
            |_, _, input| {
                let function = composite(|input: Tracer| {
                    let quantizer = TransformerEngineQuantizer::new();
                    let format = BlockScaleFormat::nvfp4();
                    let rounded = quantizer.prepare_rhs(input, format)?;
                    let maximum = rounded.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
                    Ok((rounded, format.current_scale(&maximum)?))
                });
                let (rounded, scale) = function.call(input.project_parameters::<ArrayType>()?)?;
                Ok((rounded.into_value(), scale.into_value()))
            },
            vec![],
            weights.clone().into(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        let compiled = staged.lower(&session)?.compile(&session)?;

        let execute = |values: [f32; 4]| -> Result<_, XlaError> {
            let input = Array::from_elements(weights.clone(), &values)?;
            let input = XlaArray::from_host_buffer(&session, weights.clone(), None, None, input.storage_bytes())?;
            let (output, scale) = compiled.executable().execute(&session, XlaValue::Array(input))?;
            let output = output.as_array().unwrap().copy_to_host()?.elements::<f32>()?;
            let scale = scale.as_array().unwrap().copy_to_host()?.elements::<f32>()?;
            Ok((output, scale))
        };

        // The largest magnitude rounds down to one. The two ties round in opposite directions.
        let (rounded, scale) = execute([1.003, -0.5, 0.501953125, 0.505859375])?;
        assert_eq!(rounded, [1.0, -0.5, 0.5, 0.5078125]);
        assert_eq!(scale, [1.0 / 2688.0]);

        let (rounded, scale) = execute([0.0; 4])?;
        assert_eq!(rounded, [0.0; 4]);
        assert_eq!(scale, [f32::MIN_POSITIVE]);
        Ok(())
    }

    #[test]
    fn test_transformer_engine_quantizer() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let types = [
            ArrayType::new_static(DataType::BF16, [1, 128, 256]),
            ArrayType::new_static(DataType::F32, [1, 384, 256]),
            ArrayType::new_static(DataType::BF16, [1, 130, 256]),
            ArrayType::scalar(DataType::F32),
            RandomAlgorithm::ThreeFry.state_type(),
            RandomAlgorithm::Philox.state_type(),
        ];
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let arguments = arguments.project_parameters::<ArrayType>()?;
                let function = composite(|arguments: Vec<Tracer>| {
                    let [matrix, weights, partial, scale, state, philox]: [Tracer; 6] = arguments.try_into().unwrap();
                    let (quantizer, format) = (TransformerEngineQuantizer::new(), BlockScaleFormat::nvfp4());
                    let shape = |value: &Tracer| (value.r#type().data_type(), value.r#type().static_dimensions());
                    let (state, philox) = (RandomState::new(state), RandomState::new(philox));

                    // Both orientations of an activation or gradient carry their own block and global scales.
                    let [original, transposed] =
                        quantizer.quantize_with_hadamard(&matrix, format, Some(&state))?.unwrap();
                    assert_eq!(shape(&original.elements), (DataType::F4E2M1FN, Some(vec![1, 128, 256])));
                    assert_eq!(shape(&original.scales), (DataType::F8E4M3FN, Some(vec![1, 128, 16])));
                    assert_eq!(shape(&transposed.elements), (DataType::F4E2M1FN, Some(vec![1, 256, 128])));
                    assert_eq!(shape(&transposed.scales), (DataType::F8E4M3FN, Some(vec![1, 256, 8])));
                    for value in [&original, &transposed] {
                        assert_eq!(shape(value.global_scale.as_ref().unwrap()), (DataType::F32, Some(vec![])));
                    }
                    assert!(quantizer.quantize_with_hadamard(&matrix, format, None)?.is_some());

                    // Weights keep one scale per tile, and rows keep one scale per block.
                    let supplied = BlockGlobalScale::Provided(&scale);
                    let (elements, tiles, transpose) =
                        quantizer.quantize_with_transpose(&weights, format, supplied)?.unwrap();
                    assert_eq!(shape(&elements), (DataType::F4E2M1FN, Some(vec![1, 384, 256])));
                    assert_eq!(shape(&tiles), (DataType::F8E4M3FN, Some(vec![1, 24, 16])));
                    assert_eq!(shape(&transpose), (DataType::F4E2M1FN, Some(vec![1, 256, 384])));
                    let (_, tiles) = quantizer.quantize(&weights, format, &[1, 2], Some(supplied), None)?.unwrap();
                    assert_eq!(shape(&tiles), (DataType::F8E4M3FN, Some(vec![1, 24, 16])));
                    let (_, rows) = quantizer.quantize(&weights, format, &[2], Some(supplied), None)?.unwrap();
                    assert_eq!(shape(&rows), (DataType::F8E4M3FN, Some(vec![1, 384, 16])));

                    // The quantizer reports what it cannot serve instead of selecting the portable implementation.
                    let unsupported = |request: &str| Err(TransformerEngineQuantizer::unsupported(request));
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&partial, format, None).map(|_| ()),
                        unsupported("this matrix together with its Hadamard transform"),
                    );
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&weights, format, None).map(|_| ()),
                        unsupported("this matrix together with its Hadamard transform"),
                    );
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&matrix, format, Some(&philox)).map(|_| ()),
                        unsupported("this matrix together with its Hadamard transform"),
                    );
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&matrix, BlockScaleFormat::mxfp4(), None).map(|_| ()),
                        unsupported("this block format"),
                    );
                    assert_eq!(
                        quantizer.quantize(&matrix, format, &[2], Some(supplied), Some(&state)).map(|_| ()),
                        unsupported("this matrix alone with stochastic rounding or without a global scale"),
                    );
                    assert_eq!(
                        quantizer.quantize(&matrix, format, &[2], None, None).map(|_| ()),
                        unsupported("this matrix alone with stochastic rounding or without a global scale"),
                    );
                    assert_eq!(
                        quantizer.quantize(&matrix, format, &[1], Some(supplied), None).map(|_| ()),
                        unsupported("blocks along the rows of a matrix without its Hadamard transform"),
                    );
                    assert_eq!(
                        quantizer.quantize(&partial, format, &[2], Some(supplied), None).map(|_| ()),
                        unsupported("this matrix with nearest rounding"),
                    );

                    // The product contracts the packed inputs with cuBLASLt.
                    let weights = BlockQuantizedValue::new(elements, rows).with_global_scale(scale);
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    let product =
                        quantizer.scaled_dot(&original, &weights, &dimensions, DataType::F32, DataType::BF16)?.unwrap();
                    assert_eq!(shape(&product), (DataType::BF16, Some(vec![1, 128, 384])));
                    Ok(vec![product])
                });
                Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.iter().cloned().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )
        .unwrap();

        // The program names both runtimes: the library that quantizes and the CUDA runtime that contracts.
        let lowered = staged.lower(&session)?;
        let requirements = lowered.lowered_program().invocation().runtime_requirements();
        assert_eq!(requirements.len(), 2);
        assert!(requirements.contains(&RuntimeRequirement::new(TRANSFORMER_ENGINE_RUNTIME_IDENTIFIER, ABI_VERSION)?));
        assert!(requirements.contains(&RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)));
        assert!(matches!(lowered.compile(&session), Err(XlaError::Runtime(RuntimeError::MissingProvider { .. })),));
        Ok(())
    }

    #[test]
    fn test_transformer_engine_quantizer_placement() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual)?])?;
        let replicated = Sharding::replicated(mesh.clone(), 3);
        let varying = replicated.clone().with_varying_manual_axes(["a"])?;
        let partitioned = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::Replicated, ShardingDimension::sharded(["a"]), ShardingDimension::Replicated],
        )?;
        let matrix = ArrayType::new_static(DataType::BF16, [1, 128, 256]);
        let state = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["a"])?;
        let scale = Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["a"])?;
        let types = [
            matrix.clone().with_sharding(replicated)?,
            matrix.clone().with_sharding(varying)?,
            matrix.with_sharding(partitioned)?,
            RandomAlgorithm::ThreeFry.state_type().with_sharding(state)?,
            ArrayType::scalar(DataType::F32).with_sharding(scale)?,
        ];
        StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let function = composite(move |arguments: Vec<Tracer>| {
                    let [replicated, varying, partitioned, state, scale]: [Tracer; 5] = arguments.try_into().unwrap();
                    let quantizer = TransformerEngineQuantizer::new();
                    let format = BlockScaleFormat::nvfp4();
                    let state = RandomState::new(state);

                    // Neither the transform nor the key can change the placement of the matrix's maxima and scales.
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&replicated, format, Some(&state)).map(|_| ()),
                        Err(TypeError::invalid(
                            "`NVFP4` packing cannot vary the random state along additional manual axes",
                        )
                        .into()),
                    );
                    assert_eq!(
                        quantizer.quantize_with_hadamard(&partitioned, format, None).map(|_| ()),
                        Err(TransformerEngineQuantizer::unsupported(
                            "this matrix together with its Hadamard transform",
                        )),
                    );

                    for (matrix, state) in [(&replicated, None), (&varying, Some(&state))] {
                        let pair = quantizer.quantize_with_hadamard(matrix, format, state)?.unwrap();
                        for value in pair {
                            assert_eq!(value.elements.r#type().sharding(), matrix.r#type().sharding());
                            assert_eq!(value.scales.r#type().sharding(), matrix.r#type().sharding());
                            let scalar = matrix.r#type().sharding().unwrap().scalar_coefficient();
                            assert_eq!(value.global_scale.unwrap().r#type().sharding(), Some(&scalar));
                        }
                    }

                    // A supplied global scale contributes its own manual variation to the codes and tile scales.
                    let supplied = BlockGlobalScale::Provided(&scale);
                    let (elements, scales, transposed) =
                        quantizer.quantize_with_transpose(&replicated, format, supplied)?.unwrap();
                    for value in [&elements, &scales, &transposed] {
                        assert_eq!(value.r#type().sharding(), varying.r#type().sharding());
                    }
                    Ok(vec![elements])
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        Ok(())
    }

    #[test]
    fn test_transformer_engine_quantizer_projection() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let staged = stage_projection(&session)?;
        let output = ArrayType::new_static(DataType::BF16, [1, 128, 384]);
        let expected = [
            ArrayType::new_static(DataType::U8, [384, 128]),
            ArrayType::new_static(DataType::U8, [1, 24, 16]),
            ArrayType::new_static(DataType::U8, [256, 192]),
            ArrayType::scalar(DataType::F32),
            output.clone(),
            output,
            ArrayType::new_static(DataType::BF16, [1, 128, 256]),
        ];
        assert_eq!(staged.output_types(), expected.map(Type::from));
        staged.lower(&session)?;
        Ok(())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_transformer_engine_quantizer_execution() -> Result<(), XlaError> {
        let (Some((_, client)), Ok(library)) = (cuda_client()?, env::var("RYFT_TEST_TRANSFORMER_ENGINE_LIBRARY"))
        else {
            return Ok(());
        };
        let session = || {
            // SAFETY: The environment names a trusted library, and this test submits only its own programs.
            let extensions = unsafe {
                RuntimeExtensions::new()
                    .with_provider(transformer_engine_runtime_provider(&library))?
                    .with_provider(runtime_provider())?
            };
            Session::builder().client(client).runtime_extensions(extensions).build()
        };
        let producer = session()?;

        // Every block of a row holds its maximum of 6 once and otherwise values that `f4e2m1fn` represents, so
        // nearest rounding reproduces each value with a block scale of 448 and a global scale of 1 / 448.
        const VALUES: [f32; 16] =
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let (rows, columns) = (128, 256);
        let codes = |seed: usize| {
            (0..rows * columns)
                .map(|index| if index % 16 == index / columns % 16 { 7 } else { ((index * 5 + seed) % 16) as u8 })
                .collect::<Vec<_>>()
        };
        let matrix = ArrayType::new_static(DataType::BF16, [1, rows, columns]);
        let input = |seed: usize| {
            let values = codes(seed).iter().map(|&code| VALUES[code as usize]).collect::<Vec<_>>();
            let values = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, columns]), &values)
                .unwrap()
                .convert_element_type(DataType::BF16)
                .unwrap();
            XlaArray::from_host_buffer(&producer, matrix.clone(), None, None, values.storage_bytes())
                .map(XlaValue::Array)
        };
        let state = |seed: u64| {
            let bytes = [seed.to_ne_bytes(), 0u64.to_ne_bytes()].concat();
            let ty = RandomAlgorithm::ThreeFry.state_type();
            XlaArray::from_host_buffer(&producer, ty, None, None, &bytes).map(XlaValue::Array)
        };
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let arguments = arguments.project_parameters::<ArrayType>()?;
                let function = composite(move |arguments: Vec<Tracer>| {
                    let (quantizer, format) = (TransformerEngineQuantizer::new(), BlockScaleFormat::nvfp4());
                    let state = RandomState::new(arguments[1].clone());
                    let [nearest, _] = quantizer.quantize_with_hadamard(&arguments[0], format, None)?.unwrap();
                    let [sampled, transposed] =
                        quantizer.quantize_with_hadamard(&arguments[0], format, Some(&state))?.unwrap();
                    let bytes = |value: &Tracer| value.bitcast_element_type(DataType::U8);
                    let packed = |value: &BlockQuantizedValue<Tracer>| {
                        let shape = value.elements.r#type().static_dimensions().unwrap();
                        bytes(&value.elements.reshape([1, shape[1], shape[2] / 2, 2])?)
                    };
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    let product =
                        quantizer.scaled_dot(&nearest, &nearest, &dimensions, DataType::F32, DataType::F32)?.unwrap();
                    Ok(vec![
                        packed(&nearest)?,
                        bytes(&nearest.scales)?,
                        nearest.global_scale.clone().unwrap(),
                        packed(&sampled)?,
                        bytes(&sampled.scales)?,
                        packed(&transposed)?,
                        product,
                    ])
                });
                Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            vec![Type::from(matrix.clone()), Type::from(RandomAlgorithm::ThreeFry.state_type())],
            CompilationOptions::new(producer.mesh([])?),
        )
        .unwrap();
        let lowered = staged.lower(&producer)?;
        let compiled = lowered.compile(&producer)?;
        let execute = |seed: usize, key: u64| -> Result<Vec<Array>, XlaError> {
            let outputs = compiled.executable().execute(&producer, vec![input(seed)?, state(key)?])?;
            outputs
                .iter()
                .map(|output| {
                    let XlaValue::Array(output) = output else { panic!("expected an array output") };
                    output.copy_to_host()
                })
                .collect()
        };

        let first = execute(3, 7)?;
        let expected = codes(3).chunks(2).map(|pair| pair[0] | pair[1] << 4).collect::<Vec<_>>();
        assert_eq!(first[0].elements::<u8>()?, expected);
        assert_eq!(first[1].elements::<u8>()?, vec![0x7e; rows * columns / 16]);
        assert_eq!(first[2].elements::<f32>()?, vec![6.0 / (6.0 * 448.0)]);

        // The product of the packed matrix with itself equals the product of the values up to the rounding of the
        // squared global scale, which is not a power of two.
        let values = codes(3).iter().map(|&code| VALUES[code as usize]).collect::<Vec<_>>();
        let product = first[6].elements::<f32>()?;
        for (row, other) in [(0, 0), (5, 77), (127, 64)] {
            let expected = (0..columns)
                .map(|column| values[row * columns + column] * values[other * columns + column])
                .sum::<f32>();
            assert!((product[row * rows + other] - expected).abs() <= expected.abs() * 1e-6);
        }

        // Stochastic rounding of representable values changes nothing. Equal states replay equal codes for the
        // transformed orientation, whose values lie between codes, and another state changes them.
        assert_eq!(first[3], first[0]);
        assert_eq!(first[4], first[1]);
        assert_eq!(execute(3, 7)?, first);
        let other = execute(3, 8)?;
        assert_eq!(other[..5], first[..5]);
        assert_ne!(other[5], first[5]);

        // Tile maxima cycle through four powers of two after rounding to `bf16`. The maximum of the original
        // `f32` weights is 1.003, so computing the current scale before rounding would give a different product.
        let projection = stage_projection(&producer)?.lower(&producer)?.compile(&producer)?;
        let weights = ArrayType::new_static(DataType::F32, [1, 384, 256]);
        let values = (0..384 * 256)
            .map(|index| {
                let (row, column) = (index / 256, index % 256);
                let factor = 1 << ((row / 16 + 3 * (column / 16)) % 4);
                let value = if row % 16 == column % 16 { 1.003f32 } else { (column % 16) as f32 / 16.0 };
                value / factor as f32
            })
            .collect::<Vec<_>>();
        let weights = Array::from_elements(weights, &values)?;
        let seed = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 384]), &vec![1f32; 128 * 384])?
            .convert_element_type(DataType::BF16)?;

        // Halfway values expose a change in the rounding of the activation's maximum. Its global scale, multiplied
        // by 2688, rounds just above 6. The row and paired paths must instead both use 6.
        let activations = [6.0f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.0].repeat(128 * 256 / 8);
        let activations = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 256]), &activations)?
            .convert_element_type(DataType::BF16)?;

        let run = |activations: &Array, weights: &Array| -> Result<Vec<Array>, XlaError> {
            let upload = |value: &Array| {
                XlaArray::from_host_buffer(&producer, value.r#type().into_owned(), None, None, value.storage_bytes())
                    .map(XlaValue::Array)
            };
            let inputs = vec![upload(activations)?, upload(weights)?, upload(&seed)?, state(7)?];
            projection
                .executable()
                .execute(&producer, inputs)?
                .into_iter()
                .map(|output| output.as_array().unwrap().copy_to_host())
                .collect()
        };

        let actual = run(&activations, &weights)?;
        let rounded = weights.convert_element_type(DataType::BF16)?.convert_element_type(DataType::F32)?;
        assert_eq!(actual, run(&activations, &rounded)?);
        assert_eq!(actual[3].elements::<f32>()?, [1.0 / 2688.0]);
        assert_eq!(actual[4], actual[5]);
        assert!(actual[6].to_f64s().iter().all(|&value| value.is_finite() && value > 0.0));

        // Each tile has a single scale, and transposition moves every code without rounding a second time.
        let scales =
            (0..24 * 16).map(|index| 0x7e - 8 * ((index / 16 + 3 * (index % 16)) % 4) as u8).collect::<Vec<_>>();
        assert_eq!(actual[1].elements::<u8>()?, scales);

        let elements = actual[0].elements::<u8>()?;
        let transposed = actual[2].elements::<u8>()?;
        for row in 0..384 {
            for column in 0..256 {
                let code = elements[row * 128 + column / 2] >> ((column % 2) * 4) & 15;
                assert_eq!(transposed[column * 192 + row / 2] >> ((row % 2) * 4) & 15, code);
            }
        }

        // With a zero maximum, both forward paths must still agree. Only zero weights erase the input gradient.
        let zero = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 128, 256]), &vec![0f32; 128 * 256])?
            .convert_element_type(DataType::BF16)?;
        let outputs = run(&zero, &weights)?;
        assert_eq!(outputs[4], outputs[5]);
        assert!(outputs[4].to_f64s().iter().all(|&value| value == 0.0));
        assert_eq!(outputs[6], actual[6]);

        let zero = Array::from_elements(weights.r#type().into_owned(), &vec![0f32; 384 * 256])?;
        let outputs = run(&activations, &zero)?;
        assert_eq!(outputs[3].elements::<f32>()?, [f32::MIN_POSITIVE]);
        assert_eq!(outputs[4], outputs[5]);
        assert!(outputs[4].to_f64s().iter().all(|&value| value == 0.0));
        assert!(outputs[6].to_f64s().iter().all(|&value| value == 0.0));

        // Executions on separate streams keep their own handles and states.
        let (second, third) = thread::scope(|scope| {
            let second = scope.spawn(|| execute(3, 7));
            let third = scope.spawn(|| execute(3, 8));
            (second.join().unwrap(), third.join().unwrap())
        });
        assert_eq!(second?, first);
        assert_eq!(third?, other);

        // A serialized program reloads in a session that supplies both runtimes and replays the same codes.
        let bytes = producer.serialize_program(compiled.program())?.unwrap();
        let unprivileged = Session::builder().client(client).build()?;
        assert!(matches!(
            unprivileged.deserialize_program(lowered.lowered_program(), &bytes),
            Err(XlaError::Runtime(RuntimeError::MissingProvider { .. })),
        ));
        let consumer = session()?;
        let restored = consumer.deserialize_program(lowered.lowered_program(), &bytes)?.unwrap();
        let restored = compiled.executable().with_compiled_program(Arc::new(restored));
        let outputs = restored.execute(&consumer, vec![input(3)?, state(7)?])?;
        for (output, expected) in outputs.iter().zip(&first) {
            let XlaValue::Array(output) = output else { panic!("expected an array output") };
            assert_eq!(&output.copy_to_host()?, expected);
        }
        Ok(())
    }
}
